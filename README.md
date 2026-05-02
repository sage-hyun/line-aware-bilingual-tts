# Line-Aware Bilingual TTS with Qwen3-TTS

영어와 한국어 문장이 줄 단위로 섞인 문서를 Qwen3-TTS 음성 파일로 변환하는 스크립트입니다.

권장 스크립트는 `md_to_qwen3_tts.py`입니다. 각 줄에서 한글/라틴 문자 비중을 보고 `Korean` 또는 `English`를 명시해서 생성합니다. `md_to_qwen3_tts_auto.py`는 Qwen3-TTS의 `Auto` language 모드를 비교하기 위한 실험용입니다. 실제 테스트에서는 한영 혼합 문서에서 억양이 어색해서 권장하지 않습니다.

## Files

- `md_to_qwen3_tts.py`: 권장. 줄별 우세 언어를 판정해서 TTS 생성 후 하나의 WAV로 concat
- `md_to_qwen3_tts_auto.py`: 실험용. 한영 구분 없이 `language=Auto`로 생성
- `requirements.txt`: pip 의존성
- `test.md`: 입력 문서 예시

## Environment

Windows + conda 환경 기준입니다.

```powershell
conda activate qwen-tts
pip install -r requirements.txt
```

CUDA 확인:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

SoX도 필요합니다. 설치:

```powershell
winget install ChrisBagwell.SoX
```

설치 후 새 터미널에서 확인:

```powershell
sox --version
```

스크립트는 winget 기본 설치 경로의 SoX를 자동으로 PATH에 추가하려고 시도합니다.

## Recommended Usage

짧게 테스트:

```powershell
python md_to_qwen3_tts.py test.md -o sample.wav --limit 10 --batch-size 1
```

전체 생성:

```powershell
python md_to_qwen3_tts.py test.md -o test_qwen3_tts.wav --batch-size 1
```

이미 생성된 chunk를 무시하고 다시 만들기:

```powershell
python md_to_qwen3_tts.py test.md -o test_qwen3_tts.wav --batch-size 1 --overwrite-chunks
```

언어 판정만 확인:

```powershell
python md_to_qwen3_tts.py test.md --dry-run --limit 20
```

## Output Chunks

각 줄의 음성은 `.tts_chunks`에 따로 저장됩니다. 최종 WAV 생성 시 이 chunk들을 이어붙입니다.

재실행하면 기존 chunk는 재사용합니다. 일부만 실패했을 때도 처음부터 다시 만들 필요가 없습니다.

## Korean Speech Speed

한국어가 느리게 들리면 `--korean-tempo`를 올립니다.

```powershell
python md_to_qwen3_tts.py test.md -o faster_ko.wav --korean-tempo 1.2
```

추천 범위:

```powershell
--korean-tempo 1.10
--korean-tempo 1.15
--korean-tempo 1.20
--korean-tempo 1.25
```

영어 속도도 조절할 수 있습니다.

```powershell
python md_to_qwen3_tts.py test.md -o faster.wav --english-tempo 1.1 --korean-tempo 1.2
```

## GPU Notes

GTX 1080 같은 pre-Volta GPU에서는 `float16` 생성이 불안정할 수 있습니다. 실제로 `CUDA error: device-side assert triggered`가 발생할 수 있어서, 스크립트는 `--dtype auto`일 때 GTX 1080에서는 `float32`를 기본으로 씁니다.

로그가 이렇게 나오면 정상입니다.

```text
Resolved device_map=cuda:0, dtype=float32, cuda_available=True
Model wrapper device: cuda:0
```

GTX 1080에서는 안정성을 위해 먼저 `--batch-size 1`을 권장합니다. 괜찮으면 `2` 정도까지 올려볼 수 있습니다.

```powershell
python md_to_qwen3_tts.py test.md -o test_qwen3_tts.wav --batch-size 2 --overwrite-chunks
```

## Progress and ETA

생성 중에는 배치별 진행 상황과 ETA를 출력합니다.

```powershell
python md_to_qwen3_tts.py test.md -o test_qwen3_tts.wav --progress-interval 5
```

Qwen3-TTS wrapper가 내부 토큰 단위 progress callback을 제공하지 않기 때문에, 현재 배치 안에서 몇 토큰까지 생성했는지는 알 수 없습니다. 대신 완료된 배치의 평균 초/줄을 기준으로 ETA를 계산합니다.

## Auto Mode

`md_to_qwen3_tts_auto.py`는 언어를 명시하지 않고 Qwen3-TTS의 `Auto` language 모드를 씁니다.

```powershell
python md_to_qwen3_tts_auto.py test.md -o auto_lines.wav --split-lines --limit-lines 20
```

다만 현재 문서에서는 한영 혼합 시 억양이 이상하게 나와서 권장하지 않습니다. 실제 결과물은 `md_to_qwen3_tts.py`처럼 줄별로 `English`/`Korean`을 명시하는 방식이 더 낫습니다.

## Common Issues

### `flash-attn is not installed`

무시해도 됩니다. Windows + GTX 1080에서는 설치가 까다롭고, 없어도 manual PyTorch 경로로 실행됩니다.

### `SoX could not be found`

SoX가 PATH에 없다는 뜻입니다.

```powershell
winget install ChrisBagwell.SoX
```

그래도 안 되면 새 터미널을 열고:

```powershell
sox --version
```

### `CUDA error: device-side assert triggered`

실행 중인 Python 프로세스를 종료하고 다시 실행해야 합니다. 그 다음 `float32`와 작은 batch를 쓰세요.

```powershell
python md_to_qwen3_tts.py test.md -o test_qwen3_tts.wav --dtype float32 --batch-size 1
```

### GPU 사용량이 낮아 보임

모델 다운로드, 토크나이징, WAV 저장, SoX tempo, concat은 CPU/디스크 작업입니다. GPU는 실제 모델 추론 구간에서만 올라갑니다.

확인은 다른 터미널에서:

```powershell
nvidia-smi -l 1
```

작업 관리자에서는 GPU 그래프를 `CUDA` 또는 `Compute_0`로 바꿔서 봐야 합니다.
