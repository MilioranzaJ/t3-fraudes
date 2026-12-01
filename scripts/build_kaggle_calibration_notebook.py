"""Package validation-only calibration with the same code used for prediction."""
from build_kaggle_sam_submission import notebook, write


if __name__ == "__main__":
    write("kaggle_calibracao_validacao.ipynb", notebook(
        "# T3 — Calibração e ablação na validação\n\n"
        "Anexe a competição Recod.ai/LUC e o Output de `kaggle_sam_refine` com a pasta "
        "`sam_offline`. Use Internet Off. O notebook produz `calibration.json` para "
        "os dois notebooks de inferência.",
        ['''dataset = only({p.parent for p in INPUT.glob("**/train_images") if p.is_dir()},
               "dataset da competição")
run_pipeline(["calibrate", "--data-root", str(dataset),
              "--val-csv", str(CODE / "data/splits/val.csv"),
              "--sam-model-dir", str(SAM), "--device", DEVICE,
              "--output-dir", str(WORK), "--jobs", "2"])
'''],
        extra_files=("data/splits/val.csv",),
        requires_calibration=False,
    ))
