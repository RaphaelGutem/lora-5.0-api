import subprocess
import sys
import time
import joblib

ROBUSTNESS_CASES = [
    ("ROMBO NO MEIO DA PISTA AHHHHH!!!!!", "Buracos e danos nas vias"),
    ("Tem um buraco fundo no asfalto da rua", "Buracos e danos nas vias"),
    ("A rua ficou um breu total, poste apagado", "Iluminação pública"),
    ("Lâmpada queimada na esquina deixando tudo escuro", "Iluminação pública"),
    ("Montanha de lixo e entulho fedendo na calçada", "Coleta de lixo e limpeza urbana"),
    ("Esgoto estourado jorrando água suja na porta de casa", "Saneamento e esgoto"),
    ("Boca de lobo entupida alagando tudo quando chove", "Alagamentos e drenagem"),
    ("Falta rampa para cadeirante e a calçada tá toda quebrada", "Calçadas e acessibilidade"),
    ("Árvore gigante tombando em cima dos fios da rua", "Árvores e áreas públicas"),
    ("Semáforo apagado no cruzamento causando risco de batida", "Outros problemas urbanos"),
]


def run_step(script_path: str) -> None:
    print(f"\n{'=' * 65}\nEXECUTANDO: {script_path}\n{'=' * 65}")
    subprocess.run([sys.executable, script_path], check=True)


def run_robustness_test() -> None:
    print(f"\n{'=' * 65}\nTESTE DE ROBUSTEZ SEMÂNTICA (PARÁFRASES E GÍRIAS INÉDITAS)\n{'=' * 65}")
    model = joblib.load("models/lora_classifier.joblib")
    texts = [case[0] for case in ROBUSTNESS_CASES]
    preds = model.predict(texts)
    probs = model.predict_proba(texts).max(axis=1)

    hits = 0
    for (text, expected), pred, conf in zip(ROBUSTNESS_CASES, preds, probs):
        ok = pred == expected
        hits += int(ok)
        status = "OK" if ok else "FALHA"
        print(f"[{status}] \"{text}\"")
        print(f"       Esperado: {expected} | Previsto: {pred} (Confiança={conf:.2f})")

    print(f"\nTaxa de acerto em paráfrases inéditas: {hits}/{len(ROBUSTNESS_CASES)} ({hits / len(ROBUSTNESS_CASES):.0%})")


def main() -> None:
    t0 = time.perf_counter()
    run_step("ml_pipeline/prepare_dataset.py")
    run_step("ml_pipeline/train_compare.py")
    run_step("ml_pipeline/evaluate.py")
    run_robustness_test()
    elapsed = time.perf_counter() - t0
    print(f"\n[PIPELINE COMPLETO FINALIZADO EM {elapsed:.2f} SEGUNDOS]")


if __name__ == "__main__":
    main()
