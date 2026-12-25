// Simulate only the two ring syscalls at link time. The real reader maps the
// shared queues and the simulated completion uses the real O_DIRECT file.
#include "table_store/tiered_table_store.hpp"

#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>

using namespace hdlab;

namespace {
int setup_error{};
std::atomic<bool> hold{}, inside{};
bool interrupt_after_issue{}, retry{}, corrupt{};
unsigned submissions{};
bool partial_batch{}, interrupt_forever{};

template<class T>
T read_at(int fd, off_t pos) {
    T data{};
    assert(pread(fd, &data, sizeof(data), pos) == ssize_t(sizeof(data)));
    return data;
}

template<class T>
void write_at(int fd, off_t pos, const T& data) {
    assert(pwrite(fd, &data, sizeof(data), pos) == ssize_t(sizeof(data)));
}

void wait_for(const std::atomic<bool>& flag, bool value) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (flag != value) {
        assert(std::chrono::steady_clock::now() < until);
        std::this_thread::yield();
    }
}

long setup(unsigned n, io_uring_params& p) {
    if (setup_error) {
        errno = setup_error;
        return -1;
    }
    assert(n == 64);
    int fd = memfd_create("ring", MFD_CLOEXEC);
    assert(fd >= 0 && !ftruncate(fd, IORING_OFF_SQES + 4096));
    p.features = IORING_FEAT_SINGLE_MMAP;
    p.sq_entries = p.cq_entries = n;
    p.sq_off.head = 0;
    p.sq_off.tail = 4;
    p.sq_off.array = 8;
    p.cq_off.head = 272;
    p.cq_off.tail = 276;
    p.cq_off.cqes = 280;
    return fd;
}

long enter(int fd, unsigned submit) {
    const auto index = read_at<unsigned>(fd, 276);
    assert(read_at<unsigned>(fd, 272) == index);
    if (partial_batch) {
        // Accept two requests on the first enter, then complete the whole
        // batch in reverse order. Retry only the transient failure.
        assert(!index && read_at<unsigned>(fd, 4) == 4 && submit == 4 - read_at<unsigned>(fd, 0));
        if (submit == 4) {
            write_at(fd, 0, 2u);
            return 2;
        }
        assert(submit == 2);
        write_at(fd, 0, 4u);
        for (unsigned i = 0; i < 4; ++i) {
            auto sqe = read_at<io_uring_sqe>(fd, IORING_OFF_SQES + sizeof(io_uring_sqe) * (3-i));
            io_uring_cqe cqe{};
            cqe.user_data = sqe.user_data;
            cqe.res = i == 2 ? -EAGAIN : pread(sqe.fd, reinterpret_cast<void*>(sqe.addr), sqe.len, sqe.off);
            write_at(fd, 280 + sizeof(cqe) * i, cqe);
        }
        write_at(fd, 276, 4u);
        partial_batch = false;
        return 2;
    }
    assert(read_at<unsigned>(fd, 4) == index + 1);
    assert(read_at<unsigned>(fd, 0) == index + 1 - submit);
    assert(read_at<unsigned>(fd, 8 + 4 * (index % 64)) == index % 64);
    auto sqe = read_at<io_uring_sqe>(fd, IORING_OFF_SQES + sizeof(io_uring_sqe) * (index % 64));
    assert(sqe.opcode == IORING_OP_READ && (fcntl(sqe.fd, F_GETFL) & O_DIRECT));
    assert(sqe.user_data == index + 1 && !(sqe.addr % 4096) && !(sqe.off % 4096));
    if (submit) {
        ++submissions;
        write_at(fd, 0, index + 1);
    }
    if (interrupt_after_issue || interrupt_forever) {
        interrupt_after_issue = false;
        errno = EINTR;
        return -1;
    }
    if (hold) {
        inside = true;
        wait_for(hold, false);
        inside = false;
    }
    io_uring_cqe cqe{};
    cqe.user_data = sqe.user_data + corrupt;
    if (retry) {
        retry = false;
        cqe.res = -EAGAIN;
    } else cqe.res = pread(sqe.fd, reinterpret_cast<void*>(sqe.addr), sqe.len, sqe.off);
    write_at(fd, 280 + sizeof(cqe) * (index % 64), cqe);
    write_at(fd, 276, index + 1);
    return submit;
}

DispatchStatus decode(const TableDescriptor&, std::span<const StorageView> v, MatrixView dst, Workspace) {
    *static_cast<uint8_t*>(dst.data) = *static_cast<const uint8_t*>(v.front().data);
    return DispatchStatus::Ok;
}
} // namespace

extern "C" long __wrap_syscall(long number, ...) {
    va_list args;
    va_start(args, number);
    long result;
    if (number == SYS_io_uring_setup) {
        unsigned n = va_arg(args, unsigned);
        result = setup(n, *va_arg(args, io_uring_params*));
    } else {
        assert(number == SYS_io_uring_enter);
        int fd = va_arg(args, int);
        result = enter(fd, va_arg(args, unsigned));
    }
    va_end(args);
    return result;
}

int main() {
    int fd = open("/tmp", O_TMPFILE | O_RDWR, 0600);
    assert(fd >= 0);
    std::array<uint8_t, 4096> file{};
    file[1] = 123;
    file[2] = 42;
    write_at(fd, 0, file);
    assert(!fsync(fd));
    std::array<std::byte, 1> target{};
    ReadExtent request{1, target};
    for (int err : {ENOSYS, EPERM}) {
        setup_error = err;
        IoUringReader reader(fd);
        assert(!reader.stats().using_ring && reader.stats().setup_errno == err);
        assert(reader.read({&request, 1}) && target[0] == std::byte{123});
    }
    setup_error = 0;
    {
        IoUringReader reader(fd);
        interrupt_after_issue = retry = true;
        assert(reader.stats().using_ring && reader.read({&request, 1}));
        assert(submissions == 2 && target[0] == std::byte{123});
        corrupt = true;
        assert(!reader.read({&request, 1}));
        assert(!reader.read({&request, 1}) && submissions == 3);
        assert(reader.stats().last_errno == EIO);
        corrupt = false;
    }
    {
        IoUringReader reader(fd);
        interrupt_forever = true;
        target[0] = std::byte{};
        assert(reader.read({&request, 1}) && target[0] == std::byte{123});
        assert(!reader.stats().using_ring && reader.stats().failures == 0);
        target[0] = std::byte{};
        assert(reader.read({&request, 1}) && target[0] == std::byte{123});
        interrupt_forever = false;
    }
    {
        ReadExtent batch[4];
        std::byte out[4]{};
        for (unsigned i = 0; i < 4; ++i) {
            file[0] = 10 + i;
            write_at(fd, 8192*i, file);
            batch[i] = {8192*i, {out+i, 1}};
        }
        assert(!fsync(fd));
        IoUringReader reader(fd, 4096, 4096);
        partial_batch = true;
        assert(reader.read(batch) && !partial_batch && reader.stats().reads == 5);
        for (unsigned i = 0; i < 4; ++i) assert(unsigned(out[i]) == 10 + i);
        assert(!ftruncate(fd, file.size()));
    }
    TablePart part{0, file.size(), 1, 1, 1, Dtype::U8, PinKind::EvictableCache};
    TableDescriptor desc{};
    desc.fd_lease = fd;
    desc.row_count = file.size();
    desc.width = 1;
    desc.mode = TableMode::NvmeCache;
    desc.format = QuantFormatId::Exact;
    desc.parts = {&part, 1};
    desc.cache_bytes = 2;
    desc.decode = decode;
    TieredTableStore table(desc);
    close(fd);
    constexpr uint64_t first[] = {1}, second[] = {2};
    hold = true;
    assert(table.prefetch(first, 1) == DispatchStatus::Ok);
    wait_for(inside, true);
    assert(table.prefetch(first, 1) == DispatchStatus::Ok);
    assert(table.stats().duplicates == 1);
    hold = false;
    table.drain();
    uint8_t value{};
    MatrixView out{&value, 1, 1, 1, 1, 1, Dtype::U8};
    assert(table.lookup(first, 1, out, {}) == DispatchStatus::Ok && value == 123);
    assert(table.stats().io.reads == 1);

    hold = true;
    value = 0;
    std::thread caller([&] { assert(table.lookup(second, 1, out, {}) == DispatchStatus::Invalid); });
    wait_for(inside, true);
    assert(table.prefetch({}, 2) == DispatchStatus::Ok);
    hold = false;
    caller.join();
    assert(!value && table.stats().stale == 1);
    assert(table.lookup(second, 2, out, {}) == DispatchStatus::Ok && value == 42);
    assert(table.stats().io.reads == 3);
    std::puts("Simulated ring: partial submit, reversed batch, fallback, retry, CQE validation, in-flight dedup and generation fence passed");
}
