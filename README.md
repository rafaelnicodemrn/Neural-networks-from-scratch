# Neural Networks from Scratch: Linear vs. Non-Linear Decision Boundaries

Este repositório isola e contrasta as capacidades matemáticas de arquiteturas neurais implementadas sem dependências de frameworks de alto nível (TensorFlow/PyTorch), utilizando apenas computação matricial com `NumPy`.

## Arquiteturas Implementadas

1. **Perceptron de Rosenblatt (`models/perceptron.py`)**: Classificador linear clássico baseado em uma função de ativação degrau. Demonstra a limitação do algoritmo diante de problemas não linearmente separáveis.
2. **Multilayer Perceptron / FFN (`models/mlp.py`)**: Rede Feedforward com uma camada oculta, ativação sigmoide e retropropagação (Backpropagation) otimizada com gradiente descendente baseado em lote e termo de Momentum ($\alpha$).

## Experimentos e Fronteiras de Decisão

O repositório inclui scripts experimentais na pasta `examples/` mapeando o comportamento de convergência nos cenários:
* **XOR Gate**: Validação analítica provando a incapacidade do Perceptron simples e o sucesso da MLP em mapear o espaço não-linear.
* **Make Moons Dataset**: Visualização geométrica da geração de fronteiras hiperplanas versus curvas complexas de decisão.

## Execução

```bash
pip install -r requirements.txt
python examples/xor_experiment.py
python examples/make_moons_experiment.py