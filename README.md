# 🧠 Neural Networks from Scratch

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-only-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-datasets-F7931E?logo=scikitlearn&logoColor=white)

Perceptron e Multilayer Perceptron implementados **do zero, só com NumPy** (sem TensorFlow ou PyTorch), para comparar fronteiras de decisão **lineares** e **não lineares**.

## 🏗️ O que está implementado

| Modelo | Arquivo | Descrição |
|---|---|---|
| **Perceptron de Rosenblatt** | [`models/perceptron.py`](models/perceptron.py) | Classificador linear com ativação degrau. Mostra a limitação diante de problemas não linearmente separáveis. |
| **MLP / Feedforward** | [`models/mlp.py`](models/mlp.py) | Uma camada oculta, ativação sigmoide, backpropagation com gradiente descendente em lote e termo de **momentum** (α). |

## 🧪 Experimentos

| Script | Cenário | O que demonstra |
|---|---|---|
| [`examples/xor_experiment.py`](examples/xor_experiment.py) | Porta **XOR** | O Perceptron não converge; a MLP aprende o mapeamento não linear. |
| [`examples/make_moons_experiment.py`](examples/make_moons_experiment.py) | Dataset **Make Moons** | Fronteira reta (Perceptron) versus fronteira curva (MLP). |

## 🚀 Como executar

```bash
git clone https://github.com/rafaelnicodemrn/Neural-networks-from-scratch.git
cd Neural-networks-from-scratch
pip install -r requirements.txt

python examples/xor_experiment.py
python examples/make_moons_experiment.py
```

## 📁 Estrutura

```
├── models/
│   ├── perceptron.py
│   └── mlp.py
├── examples/
│   ├── xor_experiment.py
│   └── make_moons_experiment.py
└── requirements.txt
```

> `scikit-learn` é usado apenas para gerar o dataset *Make Moons*; os modelos dependem só de NumPy. `matplotlib` desenha as fronteiras de decisão.
