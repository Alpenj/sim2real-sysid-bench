# `sim2real-sysid-bench`

**로봇 비의존(Robot-Agnostic) 자동 System Identification(SysID) & Sim-to-Real 캘리브레이션 벤치마크.**  
미지의 물리 파라미터(관절 감쇠·쿨롱 마찰·로터 관성·링크 질량/관성·구동기 강성·제어 지연)를 가진 타깃 플랜트(Real Proxy)의 노이즈 포함 텔레메트리 로그만 관측해 공칭 MuJoCo MJCF를 자동 보정하고, **완전히 분리된 미학습 검증 궤적(Held-Out Validation Trajectory)**에서 오차 축소와 파라미터 식별성을 검증한다.

---

## 핵심 파이프라인 (`src/sysid_bench/`)

| 모듈 | 역할 |
|---|---|
| `config.py` | 6축 물리 파라미터(`SysIdParams`) 및 로봇 비의존 `RobotSpec` (기본 제공: 공식 7-DoF `franka_emika_panda`) |
| `excitation.py` | 식별성 극대화용 Multi-sine Fourier 가진 궤적(`train_excitation`)과 주파수·패턴이 완전히 분리된 미학습 검증 궤적(`held_out_validation`) 생성 |
| `telemetry.py` | 표준 JSONL 텔레메트리 스키마(`time_s, q_cmd, q_meas, dq_meas, tau_meas`) 및 **CYCLO Intelligence / Hugging Face `LeRobotDataset`** CSV/JSONL 경량 어댑터(`load_lerobot_csv_or_jsonl`) |
| `simulator.py` | `MjSpec` 기반 동적 파라미터 적용, 서브스텝 선형보간 구동기 지연 버퍼, 단독 컴파일 가능한 `calibrated_model.xml` 자동 내보내기 |
| `optimizer.py` | 2단계 하이브리드 최적화: **Stage 1 멀티코어 `differential_evolution`** + **Stage 2 Trust-Region `least_squares`** + 야코비안 조건수/공선성 진단 |
| `benchmark.py` | 3단계 센서 노이즈(`0%`, `1%`, `3%`) × 3시드(`42, 43, 44`) 노이즈 강건성·비식별성(Unidentifiability) Ablation |
| `visualization.py` | Held-out 궤적 잔차 차트, 파라미터 복원·노이즈 열화 차트, Before/After 오프스크린 MP4 HUD 영상 생성 |

---

## 정량 결과 (Franka Emika Panda 7-DoF, 3 Noise Levels × 3 Seeds = 9 Runs)

- **숨겨진 타깃 플랜트(Real Proxy) 파라미터**: `damping_scale=1.85`, `frictionloss_scale=2.10`, `armature_scale=1.75`, `mass_scale=1.18`, `kp_scale=0.78`, `actuator_delay_ms=14.0 ms`
- **최적화 입력**: 오직 `train_excitation` 궤적의 노이즈 포함 `q_meas` / `dq_meas`만 사용 (미학습 검증 궤적 `held_out_validation` 및 `tau_meas`는 최적화에 미사용).

### 1. 미학습 검증 궤적(Held-Out Validation) Before vs After

| 조건 | Held-Out `q_RMSE` (deg) | Held-Out `dq_RMSE` (deg/s) | Held-Out `tau_RMSE` (N·m) | 평균 파라미터 추정 오차 (%) |
|---|---:|---:|---:|---:|
| **Nominal (Before SysID)** | **3.3106°** | **17.1257°/s** | **6.1867 N·m** | — (공칭 1.00× / 0 ms) |
| **Calibrated (0% Noise, n=3)** | **0.0007°** (-99.98%) | **0.0049°/s** (-99.97%) | **0.0016 N·m** (-99.97%) | **0.02%** |
| **Calibrated (1% Noise, n=3)** | **0.0028°** (-99.92%) | **0.0130°/s** (-99.93%) | **0.0170 N·m** (-99.72%) | **0.19%** |
| **Calibrated (3% Noise, n=3)** | **0.0083°** (-99.75%) | **0.0342°/s** (-99.80%) | **0.0732 N·m** (-98.82%) | **0.66%** |

### 2. 6축 물리 파라미터별 복원 오차(%) 및 비식별성(Unidentifiability) 순위

| 순위 (3% 노이즈 기준 민감도) | 파라미터 | Ground Truth | 0% Noise 오차 | 1% Noise 오차 | 3% Noise 오차 (±std) | Jacobian 민감도 노름 |
|---:|---|---:|---:|---:|---:|---:|
| **1 (가장 민감)** | `damping_scale` | `1.85` | 0.02% | 0.23% | **1.70% (±1.30%)** | 6.860 |
| **2** | `actuator_delay_ms` | `14.0 ms` | 0.00% | 0.16% | **0.78% (±0.55%)** | 8.458 |
| **3** | `frictionloss_scale` | `2.10` | 0.00% | 0.28% | **0.42% (±0.11%)** | 8.177 |
| **4** | `armature_scale` | `1.75` | 0.12% | 0.28% | **0.41% (±0.56%)** | **4.935 (최저)** |
| **5** | `mass_scale` | `1.18` | 0.00% | 0.07% | **0.35% (±0.09%)** | 11.024 |
| **6 (가장 강건)** | `kp_scale` | `0.78` | 0.00% | 0.09% | **0.27% (±0.15%)** | **48.401 (최고)** |

- **비식별성·공선성 진단**: Multi-sine 가진 조건에서 야코비안 조건수는 `13.02`로 양호하나, 가장 높은 공선성 쌍은 **`(damping_scale, kp_scale)` (`|cos θ| = 0.8461`)**이었고, 최저 민감도 축은 **`armature_scale` (`4.935`)**이었다. 센서 노이즈가 `3%`로 커질 때 `damping_scale`의 추정 분산이 가장 먼저 확대됨을 정량 확인했다.

---

## 시각 증거

![Held-Out Trajectory Fit](results/sysid_trajectory_fit.png)

![Parameter Recovery and Noise Robustness](results/parameter_recovery_and_noise.png)

- Before/After 비교 영상 (Franka Panda, 동일 미학습 제어 명령 인가 시 Nominal `q_err 3.62°` vs Calibrated `q_err 0.00°`): [results/comparison_panda_sysid_before_after.mp4](results/comparison_panda_sysid_before_after.mp4) (스냅샷: [results/video_frame_preview.png](results/video_frame_preview.png))
- 자동 생성 보정 모델(컴파일 검증 통과): [results/calibrated_model.xml](results/calibrated_model.xml)
- 전체 정량 리포트: [results/sysid_report.json](results/sysid_report.json)

---

## 빠른 재현 (Quickstart)

```bash
# 1. 가상환경 동기화 (Python 3.12+)
uv sync --python 3.12 --extra dev

# 2. 공식 Franka Emika Panda MJCF 내려받기 (third_party/)
uv run python scripts/fetch_assets.py

# 3. 단위·통합 테스트 및 커버리지 검증 (7 passed, 92% coverage — Panda 7-DoF + 커스텀 2-DoF 포함)
uv run pytest -v --cov=sysid_bench --cov-report=term-missing

# 4. 전체 3-Noise × 3-Seed SysID 벤치마크 및 Before/After MP4 생성
MUJOCO_GL=egl uv run sim2real-sysid --output-dir results --workers 10
```

---

## 검증 범위 및 한계 (Verification Scope)

- **검증 범위**: 현재 검증 범위는 **MuJoCo 합성 타깃 플랜트(Real Proxy) 기반 SysID 검증이며 실물 로봇 로그 검증은 미수행 상태**다. 실물 로그 투입 전 시뮬레이터 단계에서 가진 궤적 설계, 2단계 최적화 수렴성, 노이즈 강건성 및 파라미터 공선성 구조를 먼저 정량화하는 데 초점을 맞췄다.
- **모델링 가정**: 본 벤치마크는 관절별 동일 스케일 팩터(6-DoF 전역 스케일)와 가우시안 센서 잡음을 가정했다. 실물 로봇에서는 관절별 개별 마찰 비대칭, 케이블 장력, 기어 백래시 등이 추가될 수 있으며, `telemetry.py`의 `load_lerobot_csv_or_jsonl` 어댑터를 통해 CYCLO / `LeRobotDataset` 실물 로그로 확장할 수 있다.

자세한 구현·디버깅 이력은 [EXPERIMENTS.md](EXPERIMENTS.md)에 기록했다.
