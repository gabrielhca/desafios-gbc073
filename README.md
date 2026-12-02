# Desafios de Inteligência Computacional

Desafios práticos de redes neurais feitos na disciplina GBC073 – Inteligência Computacional (FACOM/UFU).

## Projeto final

Previsão semanal de internações por dengue nos 79 municípios do Rio de Janeiro com uma rede neural em grafo espaço-temporal (STGCN).

- Repositório: https://github.com/gabrielhca/STGNN-Dengue
- Página: https://gabrielhca.github.io/STGNN-Dengue/

## Desafios

| Pasta | Tema |
|---|---|
| `desafio1/` | Mapa de características para o Perceptron |
| `desafio2/` | Ativação e inicialização de pesos em redes profundas |
| `desafio3/` | Comparação de otimizadores e agendas de taxa de aprendizado no modelo STGCN de dengue |

Cada pasta tem o código (`.py` e/ou notebook) e um PDF com as explicações.

## Como rodar

Instale as dependências:

```bash
pip install torch numpy pandas
```

Desafio 1:

```bash
python desafio1/desafio1_gabriel-amorim_gabriel-moutinho.py
```

Desafio 3 (precisa do dataset do projeto STGNN-Dengue):

```bash
python desafio3/treino.py --id teste --etapa e1 --otimizador adamw --lr 0.01 \
  --agenda warmup_cos --seed 42 --dir_dataset <pasta_do_dataset> --out_dir desafio3
```

O desafio 2 é avaliado pelo harness da disciplina, que não está neste repositório.

## Tecnologias

Python, PyTorch, NumPy, pandas e Jupyter.

## O que aprendi

- Como uma transformação das entradas pode fazer um Perceptron separar dados que ele não separaria sozinho.
- Por que a inicialização dos pesos importa em redes profundas sem normalização, e como calcular o ganho certo para cada função de ativação.
- Como comparar otimizadores (SGD, Adam, AdamW, Muon) e agendas de taxa de aprendizado de forma justa, com o mesmo número de passos.
- Como montar um modelo que usa o tempo e o grafo dos municípios ao mesmo tempo para prever casos de dengue.

## Autores

- **Gabriel Antonio Gomes Moutinho** — [@IMoutinho](https://github.com/IMoutinho)
- **Gabriel Henrique Carneiro Amorim** — [@gabrielhca](https://github.com/gabrielhca)

## Estado

Concluído.
