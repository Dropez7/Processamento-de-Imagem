# PathoShift-CRC — Processamento Robusto de Imagens Histopatológicas

Trabalho final de Processamento de Imagens (UFRRJ). Pipeline de classificação de *patches* H&E de tecido colorretal (9 classes) que compara um baseline clássico com uma proposta de pré-processamento (filtro bilateral + normalização de Reinhard em CIE LAB + CLAHE) e avalia a robustez sob as perturbações de `manifests/robustness.csv`.

O relatório está em `relatorio.pdf` (fonte: `relatorio.tex`).

## Requisitos

- Python 3.10 ou superior (testado com Python 3.14.2)
- Node.js 18 ou superior, para o avaliador oficial `evaluate_pathoshift_crc.mjs`
- Apenas CPU: GPU não é necessária
- Internet na primeira execução de `train.py`: os pesos ImageNet da ResNet18 (~45 MiB) são baixados pelo torchvision e salvos em `models/resnet18_weights.pt`

Instalação das dependências:

```bash
python -m pip install -r requirements.txt
```

Versões usadas na execução reportada: numpy 2.3.5, pandas 3.0.0, opencv-python-headless 5.1.0, scikit-learn 1.9.0, torch 2.15.0 (CPU) e torchvision 0.29.2 (CPU).

## Dados

Use o pacote de imagens distribuído pela disciplina (`PathoShift-CRC-images.zip`). Extraia-o de modo que a pasta `NCT-CRC-HE-100K-NONORM/` fique na raiz deste projeto:

```
Processamento-de-Imagem/
├── NCT-CRC-HE-100K-NONORM/   (ADI/, BACK/, ..., TUM/ com os .tif)
├── manifests/                (train.csv, validation.csv, robustness.csv, labels.csv)
├── src/
└── evaluate_pathoshift_crc.mjs
```

Só são lidas as 11.250 imagens listadas em `train.csv` (9.000) e `validation.csv` (2.250). As imagens de robustez são geradas em memória, aplicando a cada imagem de validação a perturbação, os parâmetros e a *seed* indicados em `robustness.csv`.

## Execução

Na raiz do projeto, rode os quatro passos em ordem.

Windows (PowerShell):

```powershell
$env:PYTHONPATH="."
python src/eda.py
python src/train.py --data-root .
python src/evaluate_and_predict.py --data-root .
python src/error_analysis.py --data-root .
```

Linux/macOS (bash):

```bash
export PYTHONPATH=.
python src/eda.py
python src/train.py --data-root .
python src/evaluate_and_predict.py --data-root .
python src/error_analysis.py --data-root .
```

| Passo | O que faz | Tempo aproximado* |
| --- | --- | --- |
| `eda.py` | Distribuição de classes, dimensões, cor e nitidez (amostra de 495 imagens de treino) | < 1 min |
| `train.py` | Ajusta o pré-processamento e treina as 5 configurações **somente** com `train.csv` | ~10 min |
| `evaluate_and_predict.py` | Inferência em validação e robustez para as 5 configurações; gera os CSVs de entrega e roda o avaliador oficial | ~5 min |
| `error_analysis.py` | Figuras de matrizes de confusão, comparação e exemplos de acertos e falhas | < 1 min |

\* Intel Core i5-12400F (6 núcleos / 12 threads), 16 GB de RAM, sem GPU.

Para validar os CSVs manualmente com o avaliador oficial:

```bash
node evaluate_pathoshift_crc.mjs --manifest manifests/validation.csv --predictions predictions_validation.csv --output outputs/official_eval_validation.json
node evaluate_pathoshift_crc.mjs --manifest manifests/robustness.csv --predictions predictions_robustness.csv --output outputs/official_eval_robustness.json
```

## Configuração

- **Seed:** `42` (`src/utils.py`), aplicada a `random`, NumPy e PyTorch. O pipeline é determinístico em CPU.
- **Classificador:** `StandardScaler` + Regressão Logística multinomial (`C=1.0`, `max_iter=1000`) em todas as configurações. Não houve busca de hiperparâmetros.
- **Pré-processamento proposto** (`src/preprocessing.py`): filtro bilateral (`d=5`, `sigmaColor=35`, `sigmaSpace=35`) → normalização de Reinhard em CIE LAB com média/desvio-alvo estimados no treino (piso de desvio 2,0) → CLAHE no canal L (`clipLimit=1.5`, grade 8×8).

As 5 configurações treinadas (ablação):

| Nome | Extrator de características | Pré-processamento |
| --- | --- | --- |
| `baseline` | 139 descritores clássicos (histogramas RGB/HSV, LBP, Sobel, Laplaciano) | nenhum |
| `ablation_preproc_classic` | descritores clássicos | completo |
| `ablation_resnet_raw` | ResNet18 ImageNet congelada (512-d) | nenhum |
| `ablation_resnet_color` | ResNet18 | só Reinhard LAB |
| `proposed_full` | ResNet18 | completo |

**Modelo entregue:** `ablation_resnet_raw`, a configuração de maior F1-macro em `validation.csv`. A escolha fica na constante `FINAL_MODEL` em `src/utils.py`. `robustness.csv` não foi usado para nenhuma escolha.

## Saídas

- `predictions_validation.csv` e `predictions_robustness.csv`: predições do modelo entregue, no formato da Seção 11.2 do enunciado
- `outputs/metrics_summary.json`: métricas das 5 configurações (F1-macro, por classe, por perturbação, matriz de confusão, queda ΔF1, tempos)
- `outputs/official_eval_*.json`: saída do avaliador oficial
- `outputs/training_log.json`: hardware, tempos de treino e estatísticas de Reinhard
- `outputs/all_predictions/`: predições de todas as configurações
- `outputs/figures/`: figuras usadas no relatório
- `models/*.joblib`: modelos treinados (< 0,1 MiB cada)

## Resultados (F1-macro)

| Configuração | Validação | Robustez | Queda |
| --- | ---: | ---: | ---: |
| `baseline` | 0,9327 | 0,5500 | 0,3827 |
| `ablation_preproc_classic` | 0,9228 | 0,5867 | 0,3361 |
| **`ablation_resnet_raw` (entregue)** | **0,9379** | **0,8485** | **0,0894** |
| `ablation_resnet_color` | 0,9215 | 0,8061 | 0,1154 |
| `proposed_full` | 0,9298 | 0,8205 | 0,1093 |

## Dados de origem

Kather, J. N., Halama, N., & Marx, A. (2018). *100,000 histological images of human colorectal cancer and healthy tissue*. Zenodo. https://doi.org/10.5281/zenodo.1214456 (ver `CITATION.md`).

Uso exclusivamente acadêmico; não é uma ferramenta de diagnóstico clínico.
