# Regressão Linear com Gradient Descent em Python

Este projeto implementa uma **regressão linear com uma variável** usando **Gradient Descent** em Python.  
O objetivo é prever o lucro estimado de uma cidade com base na sua população.

---

## Objetivo

Treinar um modelo capaz de aprender a equação da reta:

$$
f(x) = wx + b
$$

Onde:

- $x$ representa a população da cidade
- $y$ representa o lucro estimado
- $w$ representa o peso da reta
- $b$ representa o intercepto

---

## Função de custo

Para medir o erro do modelo, foi utilizada a função de custo da regressão linear:

$$
J(w, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(f_{w,b}(x^{(i)}) - y^{(i)}\right)^2
$$

Onde:

- $m$ é o número de exemplos de treino
- $f_{w,b}(x^{(i)}) = wx^{(i)} + b$

Essa função calcula o erro médio quadrático dividido por 2.

---

## Gradiente

Para atualizar os parâmetros $w$ e $b$, o algoritmo utiliza as derivadas parciais da função de custo:

### Gradiente em relação a $w$

$$
\frac{\partial J(w,b)}{\partial w} = \frac{1}{m} \sum_{i=1}^{m} \left((wx^{(i)} + b) - y^{(i)}\right)x^{(i)}
$$

### Gradiente em relação a $b$

$$
\frac{\partial J(w,b)}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left((wx^{(i)} + b) - y^{(i)}\right)
$$

---

## Gradient Descent

O treinamento é feito por meio do algoritmo **Gradient Descent**, que ajusta os parâmetros iterativamente:

$$
w := w - \alpha \frac{\partial J(w,b)}{\partial w}
$$

$$
b := b - \alpha \frac{\partial J(w,b)}{\partial b}
$$

Onde:

- $\alpha$ é a taxa de aprendizado (*learning rate*)

O objetivo é minimizar o valor da função de custo ao longo das iterações.

---

## Funcionalidades do projeto

- Leitura dos dados a partir de arquivo `.txt`
- Implementação manual da função de custo
- Implementação manual do cálculo do gradiente
- Treinamento com Gradient Descent
- Geração de previsões
- Visualização dos dados e da reta ajustada
- Visualização da evolução do custo

---

## Tecnologias utilizadas

- Python 3
- NumPy
- Matplotlib

---

## Estrutura do projeto

```bash
ML/
├── linear.py
└── ex1data1.txt
