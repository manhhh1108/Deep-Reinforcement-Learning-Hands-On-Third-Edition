# So sanh DQN va PPO tren MountainCar

Do an tot nghiep: ung dung Deep Reinforcement Learning giai bai toan MountainCar, so sanh hai thuat toan DQN (action roi rac) va PPO (action lien tuc).

## Cau truc repo

```
demo_mountaincar/       # Pipeline chinh: train, play, models, logs
  train_dqn_mountaincar.py
  train_ppo_mountaincar.py
  train_ppo_mountaincar_tuned.py
  play_dqn_mountaincar.py
  play_ppo_mountaincar.py
  models/               # Model da train
  logs/                 # TensorBoard logs
  README_DEMO.md        # Huong dan chi tiet

bao_cao/                # Bao cao do an tot nghiep

Chapter06/              # Tham khao: DQN (sach goc)
Chapter16/              # Tham khao: PPO, TRPO, SAC (sach goc)
```

## Chay nhanh

```powershell
cd demo_mountaincar
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements_demo.txt

# Train
python train_dqn_mountaincar.py --timesteps 150000
python train_ppo_mountaincar.py --timesteps 150000

# Demo
python play_dqn_mountaincar.py
python play_ppo_mountaincar.py

# TensorBoard
tensorboard --logdir logs
```

Xem chi tiet tai [demo_mountaincar/README_DEMO.md](demo_mountaincar/README_DEMO.md).

## Tham khao

Code sach goc: [Deep Reinforcement Learning Hands-On, 3rd Edition](https://www.packtpub.com/en-us/product/deep-reinforcement-learning-hands-on-third-edition/9781835882702) - Maxim Lapan (Packt).
