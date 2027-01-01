# 모델 카드로 엔진 빌드하기

Python 3.11 이상, CMake 3.24 이상, Ninja, nvcc, Rust가 필요하다. Linux 검증에는 binutils, SM80 기계어 대조에는 cuobjdump와 nvdisasm도 필요하다. 기본값은 `features.toml`의 `80-real`이며, `public/*` 모델 카드 및 단독 `engine/` 팩은 빠른 FMA 활성화(`fast_fmad = true`, `--no-fast-fmad`로 해제 가능), `dev/*` 카드는 기존 비활성화 기본값(`--fast-fmad`로 활성화 가능)을 유지한다. 카드의 `[build]`에 `cuda_arch`와 `fast_fmad`를 지정할 수 있다. 명령행이 카드보다 우선하며 허용 아키텍처는 최상위 CMakeLists.txt에서 검사한다.

## VRAM 용량·장비별 사용 가능 모델 카드 리스트

빌드할 장비와 용량에 맞는 카드 1장을 고르면 불필요한 모델·양자화·코덱·통신 모듈이 0줄 제외된다.

| 대상 VRAM / 장비 | 선택 카드 (`--profile` + 옵션) | 포함 부품 | 0줄 제외 | 백엔드 크기 |
|---|---|---|---|---:|
| **8~12 GB** *(RTX 3060 · 텍스트/초슬림)* | `public/muse_glimmer15_fitq10 --no-vision` *(AR은 `--drafter off`)* | 글리머 + FITQ 1.0 + DFlash-2 *(선택)* | `fitq20`·비전/이미지코덱 14종·`comm`·`dma`·타 모델·개발 옵션 | 8.3~9.3 MB |
| **12~24 GB+** *(RTX 3090/5080 · T3/T4 + 5L/3L + 비전)* | `public/muse_glimmer15_fitq10 --cuda-arch 86-real` *(5080은 `120-real`)* | 글리머 + FITQ 1.0 (Dense) + 비전 + DFlash-2 | `fitq20`·`fractional_q4`·`fp8`·MoE·`comm`·`dma`·비호환 설정·타 모델·개발 옵션 | 9.0 MB *(5080: ~10 MB)* |
| **8~16 GB** *(글리머 FITQ 2.0)* | `public/muse_glimmer15_fitq20` *(텍스트만 `--no-vision`)* | 글리머 + FITQ 2.0 (Dense) + 비전 + DFlash-2 | `fitq10`·`fractional_q4`·`fp8`·MoE·`comm`·`dma`·비호환 설정·타 모델·개발 옵션 | 15.9~16.0 MB |
| **64~80 GB** *(단일 A100/170HX)* | `dev/qwen38_fn` · `dev/qwen4_35b` · `dev/gemma4` | 선택한 단일 모델 + 해당 포맷 | 타 모델·미선택 포맷 *(Gemma는 `fitq`/`comm`/`dma` 0)* | 1.7~15.2 MB |
| **160 GB** *(2× 170HX · 딥시크 TP2)* | `dev/deepseek_v41_fitq20` *(드래프터 시 `--drafter dynamic`)* | 딥시크 + FITQ 2.0 + Engram + 통신 | `fitq10`·MXFP·비전/이미지코덱·타 모델 | 25.5~26.1 MB |
| **320 GB** *(4× 170HX · 딥시크 TP4)* | `dev/deepseek_v41_mxfp` | 딥시크 + MXFP4/FP8 + Engram + 통신 | `fitq10`·`fitq20`·비전/이미지코덱·타 모델 | 21.6 MB |
| **통합 검증 / 개발 중** | `dev/all` / `dev/glm53_flash` | 전체 모델 / 개발 중 모델 격리 | 공개 배포본에 0줄 미노출 | 60.7 MB |


## 공개 카드 선택

T3 5L은 `public/muse_glimmer15_fitq10`, 2.0 체크포인트는 `public/muse_glimmer15_fitq20`을 선택한다. 두 카드 모두 비전과 동적 보조 모델을 포함한다. 기존 `public/muse_glimmer15`는 1.0만 선택한다. 두 양자화 형식을 모두 넣으려면 개발용 `dev/muse_glimmer15`를 사용한다.

```sh
python3 tools/build.py --profile public/muse_glimmer15_fitq10 --export-sources /out/t3
python3 tools/build.py --profile public/muse_glimmer15 --quant fitq20 --vision --drafter dynamic --verify
python3 tools/build.py --profile public/muse_glimmer15 --quant fitq10 --no-vision --drafter off --verify
```

`--quant`는 기존 선택을 교체한다. `--vision`과 `--no-vision`은 Rust 이미지 의존성도 함께 제어한다. Glimmer는 자체 비전 및 보조 모델 구현을 사용한다. 공개 카드의 `drafter_binding`은 `off` 또는 `dynamic`만 허용한다. 후자는 실행 시 호환 보조 모델을 선택한다.

## 독립 소스 팩

새 폴더나 빈 폴더로 내보낸다. 모델과 기능은 내보내기 전에 정한다. 내보낸 뒤에는 아키텍처와 FMA 설정만 바꿀 수 있다. 원본 저장소 없이 압축을 푼 폴더에서 실행한다.

**Windows · RTX 5080** — MSVC x64 개발자 셸에서 CUDA 12.8 이상과 Ninja, Rust MSVC를 준비한 뒤 `python tools\build.py --cuda-arch 120-real --fast-fmad --verify`를 실행한다.

빌더가 `hdlab_backend.dll`을 `hdlab-serve.exe`, `hdlab-worker.exe` 옆에 복사한다. 검증에는 cuobjdump와 PE 바이트 검사를 사용한다. `--no-fast-fmad`로 카드의 활성화 설정을 해제한다.

```sh
python3 tools/build.py --jobs 4 --verify
cargo build --locked --workspace --bins -j4
cargo test --locked --workspace --lib --bins -j4
cmake -S . -B build/host -G Ninja -DHDLAB_WITH_CUDA=OFF -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/host -j4
ctest --test-dir build/host --no-tests=error --output-on-failure -j4
```

빌드 후 원본 저장소에서 같은 카드와 기능으로 `python3 tools/build.py --profile public/muse_glimmer15_fitq10 --audit-dir /out/t3`를 실행한다. 배포할 때는 빌드 결과물이 들어가지 않도록 빈 디렉터리에 다시 내보낸다. `sources.json`의 경로는 Windows에서도 슬래시로 기록한다.

## 내부 개발과 검증

[조합별 클린 빌드 측정과 재현성 기록](MODULAR_BUILD_MATRIX.md)에서 비교 조건과 산출물 해시를 확인할 수 있다.

```sh
python3 tools/build.py --profile dev/all --jobs 4 --verify
python3 tools/build.py --profile dev/deepseek_v41_fitq20 --quant mxfp --no-vision --drafter off --verify
python3 tools/build.py --profile dev/deepseek_v41_fitq20 --drafter dynamic --verify
python3 tools/build.py --profile dev/qwen38_fn --no-vision --drafter dynamic --verify
python3 tools/build.py --profile dev/gemma4 --vision --verify
python3 ci/check_features_sync.py --self-test
python3 ci/test_modular_cards.py
```

Qwen 3.8과 Qwen4-35B는 공용 드라이버의 DraftRing 때문에 빌드할 때 `dynamic`이 필요하다. Gemma4의 비전 ON은 이미지 의존성 빌드만 검증한다. 현재 드라이버는 이미지 입력을 지원하지 않는다. 통신 모듈은 다중 GPU 모델이 필요할 때만 포함한다. BounceDma는 현재 전용 호스트 테스트에서만 사용한다. 내부 전용 `fused`는 예약값이며 선택하면 오류가 발생한다. GLM53은 `model_glm53_flash`와 `HDLAB_ENABLE_MODEL_GLM53`로 관리한다. 소스가 없으면 전체 카드에서만 건너뛴다.

Linux 산출물은 `build/<tier>/<name>/cuda/libhdlab_backend.so`와 `rust/release/hdlab-{serve,worker}`다. CPU 호스트에서는 개발 도구와 Cargo 의존성이 준비된 이미지로 다음처럼 실행한다.

```sh
docker run --rm --runtime=runc -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=void --cpus=4 -v "$PWD:/src" -w /src "$IMAGE" nice -n 15 python3 tools/build.py --jobs 4 --verify
```

`--verify-sass-vs <ref.so>`를 반복하면 같은 도구 버전으로 생성한 SM80 기준본들과 비교한다. 각 커널의 기계어 바이트, 레지스터와 스택, ptxas의 스필 기록을 대조한다. 실행 파일의 `--self-test`는 체크포인트 없는 호스트 모의 드라이버에서 수행한다. 실제 추론은 별도 검증 대상이다.
