from _bootstrap import PROJECT_ROOT 
from industrial_inspection.training.ablation_study import main
#这是消融实验入口。它调用 `industrial_inspection.training.ablation_study.main()`。
#它用于一次性按固定配置训练四组模型：Baseline、Attention、BiFPN、BiFPN + Attention。

if __name__ == "__main__":
    main()
