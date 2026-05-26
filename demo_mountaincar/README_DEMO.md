# Demo so sánh DQN và PPO trên MountainCar

Demo này dùng Python, Gymnasium và Stable-Baselines3 để train nhanh hai thuật toán Deep Reinforcement Learning:

- DQN trên `MountainCar-v0`, môi trường có action rời rạc.
- PPO trên `MountainCarContinuous-v0`, môi trường có action liên tục.

Mục tiêu là tạo một demo dễ chạy trên máy cá nhân và dễ giải thích khi báo cáo đồ án.

## 1. Bài toán MountainCar

MountainCar mô phỏng một xe nhỏ nằm trong thung lũng giữa hai ngọn núi. Xe không đủ lực để leo thẳng lên đỉnh bên phải. Vì vậy, agent phải học chiến lược:

1. Lùi xe sang trái để lấy đà.
2. Tăng tốc sang phải.
3. Dùng động năng để leo qua đỉnh núi.

Trong môi trường này, state thường gồm:

- Vị trí của xe.
- Vận tốc của xe.

Reward khuyến khích agent hoàn thành mục tiêu càng nhanh càng tốt.

## 2. Reinforcement Learning là gì?

Reinforcement Learning, hay học tăng cường, là cách huấn luyện agent thông qua tương tác thử và sai với environment.

Vòng lặp cơ bản:

1. Agent quan sát state hiện tại.
2. Agent chọn action.
3. Environment trả về state mới và reward.
4. Agent dùng reward để cập nhật cách ra quyết định.

Mục tiêu cuối cùng là học một policy giúp tổng reward trong dài hạn cao nhất.

## 3. Các khái niệm chính

- Agent: đối tượng học và ra quyết định. Trong demo này, agent là bộ điều khiển xe.
- Environment: môi trường mô phỏng. Ở đây là `MountainCar-v0` hoặc `MountainCarContinuous-v0`.
- State: thông tin agent quan sát được, ví dụ vị trí và vận tốc xe.
- Action: hành động agent chọn.
- Reward: điểm thưởng hoặc phạt sau mỗi hành động.

## 4. DQN cho action rời rạc

DQN, viết tắt của Deep Q-Network, phù hợp với bài toán có số lượng action hữu hạn.

Trong `MountainCar-v0`, xe có 3 hành động:

- `0`: đẩy sang trái.
- `1`: không đẩy.
- `2`: đẩy sang phải.

DQN dùng mạng neural để học Q-value cho từng action. Q-value biểu diễn mức độ tốt của một action tại một state. Khi chạy, agent chọn action có Q-value tốt nhất.

Kiến trúc trong demo:

- Input: state gồm 2 giá trị, là vị trí và vận tốc.
- Mạng neural: `MlpPolicy` mặc định của Stable-Baselines3, gồm các lớp fully connected nhỏ, phù hợp với state dạng vector.
- Output: 3 Q-value, tương ứng 3 action `0`, `1`, `2`.
- Khi test: chọn action có Q-value cao nhất với `deterministic=True`.

## 5. PPO cho action liên tục

PPO, viết tắt của Proximal Policy Optimization, học trực tiếp policy thay vì học Q-value cho từng action.

Trong `MountainCarContinuous-v0`, action là lực đẩy liên tục, thường nằm trong khoảng `[-1, 1]`. Agent không chỉ chọn trái, đứng yên, hoặc phải, mà chọn một giá trị lực cụ thể.

PPO cập nhật policy ổn định hơn nhờ cơ chế clipping. Clipping giới hạn mức thay đổi policy sau mỗi lần cập nhật, giúp quá trình train ít bị nhảy quá xa.

Kiến trúc trong demo:

- Input: state gồm 2 giá trị, là vị trí và vận tốc.
- Mạng neural: `MlpPolicy` của Stable-Baselines3.
- Actor: sinh ra action liên tục, tức lực đẩy xe trong khoảng `[-1, 1]`.
- Critic: ước lượng value `V(s)` để đánh giá state hiện tại.
- Khi test: dùng policy đã học với `deterministic=True`.

## 6. Cài đặt môi trường

Khuyến nghị dùng Python 3.10 hoặc 3.11 trên Windows.

Từ thư mục gốc repo, chạy:

```powershell
cd demo_mountaincar
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements_demo.txt
```

Nếu bạn đã có virtual environment ở thư mục gốc repo thì chỉ cần activate môi trường đó rồi chạy:

```powershell
pip install -r demo_mountaincar\requirements_demo.txt
```

## 7. Train DQN

Từ thư mục `demo_mountaincar`, chạy:

```powershell
python train_dqn_mountaincar.py --timesteps 150000
```

Model sẽ được lưu tại:

```text
models/dqn_mountaincar.zip
```

TensorBoard log sẽ được ghi vào:

```text
logs/dqn_mountaincar
```

Nếu máy yếu, có thể thử:

```powershell
python train_dqn_mountaincar.py --timesteps 100000
```

Nếu reward chưa tốt, train lâu hơn:

```powershell
python train_dqn_mountaincar.py --timesteps 200000
```

## 8. Xem DQN chạy

Sau khi train xong:

```powershell
python play_dqn_mountaincar.py
```

Chạy 5 episode:

```powershell
python play_dqn_mountaincar.py --episodes 5
```

Nhấn `Ctrl+C` để dừng nếu đang chạy liên tục.

## 9. Train PPO

Từ thư mục `demo_mountaincar`, chạy:

```powershell
python train_ppo_mountaincar.py --timesteps 150000
```

Model sẽ được lưu tại:

```text
models/ppo_mountaincar.zip
```

TensorBoard log sẽ được ghi vào:

```text
logs/ppo_mountaincar
```

Nếu muốn train nhanh hơn để thử:

```powershell
python train_ppo_mountaincar.py --timesteps 100000
```

Nếu kết quả chưa ổn định:

```powershell
python train_ppo_mountaincar.py --timesteps 200000
```

## 10. Xem PPO chạy

Sau khi train xong:

```powershell
python play_ppo_mountaincar.py
```

Chạy 5 episode:

```powershell
python play_ppo_mountaincar.py --episodes 5
```

Nhấn `Ctrl+C` để dừng nếu đang chạy liên tục.

## 11. Mở TensorBoard

Từ thư mục `demo_mountaincar`, chạy:

```powershell
tensorboard --logdir logs
```

Sau đó mở trình duyệt tại:

```text
http://localhost:6006
```

Trong TensorBoard, có thể xem các biểu đồ reward, loss và thông tin train khác. Nếu muốn xem riêng từng thuật toán:

```powershell
tensorboard --logdir logs\dqn_mountaincar
tensorboard --logdir logs\ppo_mountaincar
```

## 12. Kết quả train và chọn trọng số

Trong lúc train, code dùng `EvalCallback` để đánh giá model định kỳ sau mỗi `5000` timesteps. Mỗi lần đánh giá chạy `5` episodes và tính `mean_reward`.

Các file trọng số sau train:

- `models/dqn_mountaincar.zip`: model DQN tốt nhất được chọn để demo.
- `models/dqn_mountaincar_final.zip`: model DQN ở timestep cuối cùng.
- `models/dqn_best/best_model.zip`: best model gốc do callback lưu.
- `models/ppo_mountaincar.zip`: model PPO tốt nhất được chọn để demo.
- `models/ppo_mountaincar_final.zip`: model PPO ở timestep cuối cùng.
- `models/ppo_best/best_model.zip`: best model gốc do callback lưu.

File `play_dqn_mountaincar.py` và `play_ppo_mountaincar.py` luôn load model chính:

```text
models/dqn_mountaincar.zip
models/ppo_mountaincar.zip
```

Vì vậy khi demo, bạn chỉ cần chạy file `play_*`, không cần tự chọn lại file weight.

Cách đọc kết quả:

- Với `MountainCar-v0`, reward thường là số âm vì mỗi step bị phạt `-1`. Model tốt hơn là model có reward ít âm hơn, ví dụ `-120` tốt hơn `-200`.
- Với `MountainCarContinuous-v0`, model tốt thường đạt reward dương cao khi xe leo được tới đỉnh.
- Kết quả cuối cùng được in ra sau train dưới dạng `mean_reward` và `std_reward` trên `10` episodes.
- TensorBoard dùng để quan sát xu hướng reward tăng dần, không nên chỉ nhìn một episode đơn lẻ.

Bảng kết quả nên ghi vào báo cáo sau khi bạn train trên máy:

| Thuật toán | Môi trường | Timesteps | Mean reward | Nhận xét |
| --- | --- | ---: | ---: | --- |
| DQN | `MountainCar-v0` | `200000` | ghi từ terminal | Action rời rạc, học cách lùi lấy đà |
| PPO | `MountainCarContinuous-v0` | `200000` | ghi từ terminal | Action liên tục, điều khiển lực mượt hơn |

## 13. Lỗi phổ biến trên Windows

### Lỗi PowerShell không cho activate virtual environment

Nếu chạy `.\.venv\Scripts\Activate.ps1` bị chặn, mở PowerShell bằng quyền user bình thường và chạy:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Sau đó activate lại virtual environment.

### Lỗi thiếu pygame khi render

Nếu play bị lỗi liên quan đến `pygame`, cài lại classic-control:

```powershell
pip install "gymnasium[classic-control]==0.29.1"
```

Hoặc:

```powershell
pip install pygame
```

### Cửa sổ render không hiện

Kiểm tra các điểm sau:

- Đảm bảo chạy file `play_*.py`, không phải file train.
- Đảm bảo dùng môi trường có giao diện desktop, không chạy trong terminal remote không hỗ trợ GUI.
- Đảm bảo model `.zip` đã tồn tại trong thư mục `models`.

### Lỗi cài torch hoặc stable-baselines3

Khuyến nghị dùng Python 3.10 hoặc 3.11. Sau đó cập nhật pip:

```powershell
python -m pip install --upgrade pip setuptools wheel
```

Rồi cài lại:

```powershell
pip install -r requirements_demo.txt
```

## 14. Có mô phỏng 3D được không?

Có thể làm 3D, nhưng Gymnasium `MountainCar-v0` và `MountainCarContinuous-v0` mặc định chỉ cung cấp mô phỏng 2D.

Nếu muốn 3D, cách hợp lý là tách phần train và phần hiển thị:

- Train vẫn dùng Gymnasium và Stable-Baselines3 như demo hiện tại.
- Visualizer 3D đọc state của xe, gồm vị trí và vận tốc.
- Dùng thư viện khác để vẽ cảnh 3D, ví dụ PyBullet, Panda3D, Unity, hoặc một visualizer web bằng Three.js.

Tuy nhiên, 3D không làm thuật toán học tốt hơn trong demo này. Nó chỉ thay đổi phần hiển thị. Vì mục tiêu đồ án là so sánh DQN và PPO, bản demo hiện tại dùng renderer 2D mặc định để dễ cài, dễ chạy và ít lỗi hơn.

## 15. Gợi ý trình bày khi demo

Khi demo trước giảng viên, có thể trình bày theo thứ tự:

1. Giới thiệu bài toán MountainCar: xe phải lùi lại để lấy đà rồi leo lên núi.
2. Giải thích state gồm vị trí và vận tốc.
3. Giải thích reward giúp agent học cách hoàn thành mục tiêu.
4. Chạy train DQN hoặc mở TensorBoard log đã train trước.
5. Chạy `play_dqn_mountaincar.py` để xem xe dùng action rời rạc.
6. Giải thích DQN học Q-value cho 3 action: trái, không đẩy, phải.
7. Chạy train PPO hoặc mở TensorBoard log đã train trước.
8. Chạy `play_ppo_mountaincar.py` để xem xe dùng lực đẩy liên tục.
9. Giải thích PPO học trực tiếp policy và cập nhật ổn định nhờ clipping.
10. So sánh kết quả và nêu trường hợp sử dụng phù hợp của mỗi thuật toán.

Nên train model trước buổi demo để tránh mất thời gian chờ trên lớp.

## 16. Kết luận so sánh DQN và PPO

DQN phù hợp với môi trường có action rời rạc. Trong demo này, DQN chọn một trong ba hành động: đẩy trái, không đẩy, hoặc đẩy phải. Cách giải thích trực quan là DQN học điểm Q-value cho từng action rồi chọn action tốt nhất.

PPO phù hợp hơn với môi trường có action liên tục. Trong demo này, PPO điều khiển lực đẩy của xe bằng một giá trị liên tục. PPO học policy trực tiếp và dùng clipping để cập nhật ổn định hơn.

MountainCar cho thấy một ý tưởng quan trọng của Reinforcement Learning: hành động tốt trước mắt chưa chắc tốt về lâu dài. Xe phải lùi lại trước, dù có vẻ đi xa mục tiêu, để lấy đà và đạt mục tiêu cuối cùng.
