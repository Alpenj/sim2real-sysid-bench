# System Identification Experiment & Debugging Log

## 1. 실험 환경
- **하드웨어/OS**: Intel Core Ultra 9 185H (16C/22T), 30 GiB RAM, NVIDIA GeForce RTX 4070 Laptop GPU, Ubuntu 24.04.5 LTS
- **소프트웨어**: Python 3.12.3, `uv 0.13.9`, `mujoco 4.1.0`, `scipy 1.18.1`, `pytest 9.2.0`
- **로봇 모델**: `google-deepmind/mujoco_menagerie` 공식 `franka_emika_panda/scene.xml` (7-DoF, `third_party/` gitignored)

## 2. 핵심 디버깅 및 1원칙 검증 이력

### Issue 1 — `panda.xml` 공칭 `frictionloss = 0.0` 및 과강성 `kp = 4500` 진단
- **발견**: 공식 `franka_emika_panda/scene.xml`의 7개 관절을 직접 조회한 결과 `dof_frictionloss = 0.000`이었고, 위치 구동기 게인이 `kp = 2000–4500 N·m/rad`로 매우 높았다.
- **영향**: `frictionloss`가 `0.0`이면 곱셈 스케일링(`0.0 * frictionloss_scale`)이 무효(no-op)가 되며, 초고강성 PD는 물리 감쇠·관성·마찰의 동역학 신호를 마스킹한다.
- **조치**: `RobotSpec`에 실전 컴플라이언트 임피던스 기준값(`kp = 80–220 N·m/rad`, `kd = 7–18 N·m·s/rad`, 공칭 `frictionloss = 0.7–1.8 N·m`)을 명시하고, 공칭 모델과 보정 모델 모두 동일 기준에서 파라미터 스케일링 및 `calibrated_model.xml` 내보내기를 수행하도록 통일했다.

### Issue 2 — `apply_params_inplace()`와 `MjSpec` 컴파일 결과 불일치 (`mj_setConst` 누락)
- **증상**: `test_inplace_params_match_mjcf_compile_and_export`에서 직접 컴파일한 모델과 인플레이스 갱신 모델 간 `dof_invweight0`가 `4.807`만큼 차이나며 궤적 불일치 발생.
- **원인**:
  1. `panda.xml` 일부 링크가 대각 `inertia` 대신 6원소 `fullinertia`를 사용해 `MjSpec` 스케일링 시 `body.fullinertia`를 함께 처리해야 했다.
  2. 컴파일 후 `model.body_mass` / `body_inertia`를 인플레이스로 변경할 때 `mujoco.mj_setConst(model, data)`를 호출하지 않으면 `dof_invweight0` 등 제약 솔버 상수가 갱신되지 않는다.
- **조치**: `_configure_spec()`에서 `body.fullinertia`와 `body.inertia`를 모두 처리하고, `apply_params_inplace()` 끝에 `mujoco.mj_setConst(model, mujoco.MjData(model))`를 추가해 `q_meas` 및 `tau_meas` 정합성을 단위 테스트로 검증했다.

### Issue 3 — `calibrated_model.xml`의 `meshdir` 상대 경로 처리
- **증상**: `spec.meshdir`를 `spec.to_xml()` 이전에 `../third_party/...`로 변경하면 MuJoCo가 `to_xml()` 내부 컴파일 단계에서 원본 XML 디렉터리 기준으로 메시를 찾다 실패.
- **조치**: 원본 `meshdir`로 `spec.to_xml()`을 생성한 뒤 출력 XML 문자열의 `meshdir="assets"`를 저장 위치 기준 상대 경로(저장소 외부 임시 디렉터리는 절대 경로)로 치환하고, 직후 `mujoco.MjModel.from_xml_path()`로 컴파일 가능성을 자동 검증했다(`xml_compile_verified: true`).

### Issue 4 — 이산 구동기 지연(`actuator_delay_ms`)의 연속 최적화 정밀도
- **설계**: `dt = 0.002 s` 물리 스텝 링 버퍼에 **분수 스텝 선형 보간(fractional-step linear interpolation)**을 적용해 `actuator_delay_ms`에 대한 잔차를 연속 미분 가능하게 만들었다.
- **효과**: Stage 2 `least_squares`가 `14.0 ms` 타깃 지연을 `0%` 노이즈에서 `13.9997 ms` (`0.00%` 오차), `1%` 노이즈에서 `14.0207 ms` (`0.16%` 오차), `3%` 노이즈에서 `13.9306 ms` (`0.78%` 오차)로 서브밀리초 단위까지 복원했다.

## 3. 노이즈 강건성 및 비식별성(Unidentifiability) 정량 분석
- **Held-Out 검증 오차**:
  - 공칭 모델(Before): `q_RMSE = 3.3106°`, `dq_RMSE = 17.1257°/s`, `tau_RMSE = 6.1867 N·m`
  - 보정 모델(After, 3% 센서 노이즈): `q_RMSE = 0.0083° (-99.75%)`, `dq_RMSE = 0.0342°/s (-99.80%)`, `tau_RMSE = 0.0732 N·m (-98.82%)`
- **비식별성 진단**:
  - 야코비안 조건수 `13.02`, 최대 공선성 쌍 `(damping_scale, kp_scale)` (`|cos θ| = 0.8461`), 최저 민감도 축 `armature_scale` (`4.935`).
  - 노이즈가 `0% → 3%`로 증가할 때 `kp_scale`은 `0.27%`로 가장 안정적인 반면, `damping_scale`은 `0.02% → 1.70% (±1.30%)`로 가장 빠르게 흔들렸다.

## 4. 검증 범위 (Honest Scope)
- 현재 검증 범위는 **MuJoCo 합성 타깃 플랜트 기반 SysID 검증이며 실물 로봇 로그 검증은 미수행 상태**다.
- 추후 실물 Franka Panda 또는 ROBOTIS CYCLO/LeRobotDataset 로그가 확보되면 `load_lerobot_csv_or_jsonl()` 어댑터로 동일 최적화 파이프라인에 바로 투입할 수 있다.
