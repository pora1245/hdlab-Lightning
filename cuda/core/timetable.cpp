#include "timetable.hpp"

extern "C" void hdlab_timetable_install(timetable::Sink callback) {
    timetable::sink = callback;
}
