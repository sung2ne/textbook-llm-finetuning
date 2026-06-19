"""시드 효과 확인을 위한 다중 실험 실행."""
import subprocess

seeds = [42, 1234, 0]
results = {}

for seed in seeds:
    cmd = [
        "python", "train.py",
        f"--seed={seed}",
        f"--output_dir=./output_seed_{seed}",
    ]
    print(f"시드 {seed} 실험 시작")
    subprocess.run(cmd, check=True)
    # eval_loss는 trainer callback에서 저장된다고 가정
    results[seed] = f"./output_seed_{seed}/eval_results.json"

print("실험 완료. 결과를 비교하세요:")
for seed, path in results.items():
    print(f"  시드 {seed}: {path}")
