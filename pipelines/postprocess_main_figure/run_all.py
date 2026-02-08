import hydra
from omegaconf import DictConfig

from pipelines.postprocess_main_figure.compute_death_rates import (
    compute_death_rates_main,
)
from pipelines.postprocess_main_figure.compute_degree_distributions import (
    compute_degree_distributions_main,
)
from pipelines.postprocess_main_figure.evaluate_jaccard_clean import (
    evaluate_jaccard_clean,
)


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
def main(cfg: DictConfig):
    compute_death_rates_main(cfg)
    compute_degree_distributions_main(cfg)
    evaluate_jaccard_clean(cfg)


if __name__ == "__main__":
    main()
