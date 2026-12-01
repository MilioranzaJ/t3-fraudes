"""Package the final local test with the same offline predictor used on Kaggle."""
from build_kaggle_sam_submission import notebook, write


if __name__ == "__main__":
    write("kaggle_local_test.ipynb", notebook(
        "# T3 — Teste local final\n\nInternet Off. Anexe a competição, sam_offline e calibration.json. "
        "Execute uma vez após congelar o método. A ablação é feita na validação.",
        ['''RODAR_TESTE = False
if not RODAR_TESTE:
    raise RuntimeError("Habilite apenas para a avaliação única da versão congelada.")

from src.final_method.score import main as run_score
dataset = only({p.parent for p in INPUT.glob("**/train_images") if p.is_dir()}, "dataset do teste local")
split = CODE / "data/splits/test.csv"
output = WORK / "predicoes_teste.csv"
baseline = WORK / "predicoes_baseline.csv"
run_pipeline(["predict", "--data-root", str(dataset), "--split-csv", str(split),
              "--output", str(output), "--baseline-output", str(baseline), "--allow-test", *ARGS])
run_score(["--data-root", str(dataset), "--split-csv", str(split),
           "--predictions", str(output), "--baseline-predictions", str(baseline), "--output", str(WORK / "resultados_teste.json")])
'''],
        extra_files=("data/splits/test.csv",),
    ))
