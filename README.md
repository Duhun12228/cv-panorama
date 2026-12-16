# Panorama Stitching from Scratch (NumPy)

스마트폰 영상으로 파노라마를 만드는 파이프라인과 실험(E1a–E9) 코드.
특징점 검출부터 블렌딩까지 NumPy로 구현했고, OpenCV는 입출력·색 변환·그리기에만 사용했다.

## 설치

```bash
pip install -r requirements.txt
```

## 데이터

| 경로 | 내용 |
|---|---|
| `videos/` | 원본 영상 Set1.mp4, Set2.mp4 (용량 문제로 저장소 제외, [Google Drive](https://drive.google.com/drive/folders/1yS6uziLF7U2M2gMCojcwEjfePdC4kBS7?usp=sharing)) |
| `Set1_frames/`, `Set2_frames/` | 추출 프레임 + summary.json |
| `Set1_every{5,15,30,60}/` | E7용 프레임 |
| `checkpoints.json` | 쌍별 수동 체크포인트 5점 |
| `results/` | 실험별 CSV, 그림, 최종 파노라마 |

프레임 추출:

```bash
python extract_frames.py videos/Set1.mp4 --set 1 --hfov 72 -o Set1_frames
python extract_frames.py videos/Set2.mp4 --set 2 --hfov 72 -o Set2_frames
for n in 5 15 30 60; do python extract_frames.py videos/Set1.mp4 --set 1 --hfov 72 --every $n -o Set1_every$n; done
```

## 실행

파노라마:

```bash
python main.py --frames Set1_frames
python main.py --frames Set2_frames
```

주요 옵션: `--detector sift|harris`, `--ratio`, `--iters`, `--tau`, `--ref first|middle`, `--warp inverse|forward`, `--interp bilinear|nearest`, `--band`.

실험 (결과는 `results/<이름>/`):

```bash
python main.py --exp E1a   # Harris vs SIFT
python main.py --exp E1b   # SIFT 개선 + ablation
python main.py --exp E2    # ratio test
python main.py --exp E3    # 4점 vs 재추정, 정규화
python main.py --exp E4    # RANSAC 반복 수, τ
python main.py --exp E5    # forward/inverse, nearest/bilinear
python main.py --exp E6    # 블렌딩 밴드 폭
python main.py --exp E7    # 프레임 간격 (Set1_every* 필요)
python main.py --exp E8    # 기준 프레임
python main.py --exp E9    # Set 2 시차
```

체크포인트 다시 찍기: `python mark_checkpoints.py`

## 구조

```
pipeline/
  imgproc.py     Gaussian 블러, 기울기, 최댓값 필터
  harris.py      Harris 코너
  sift.py        SIFT 검출·기술자 (E1b 개선 옵션 포함)
  matching.py    최근접 이웃 + ratio test
  homography.py  DLT, 좌표 정규화, RANSAC
  stitch.py      체이닝, 캔버스, 워핑, 블렌딩
  panorama.py    전체 파이프라인
experiments.py   E1a–E9
main.py          CLI
```
