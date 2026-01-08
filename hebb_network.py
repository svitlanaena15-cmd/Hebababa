#Світлана Єна F2-25-1-ПІ Лабораторна 1 Нейромережа ХЕББА
#ТУТ ЛОГІКА МЕРЕЖІ
import numpy as np

def train_hebb(inputs, outputs, lr):
    #Ця функця це і є тренування мережі Хебба!!!!
     #inputs це матриця розміру N x D, N зразків, D - розмір вектора
    #outputs - матриця (N x M) бажаних виходів (one-hot)
    #lr - швидкість навчання n
    #повертає матрицю ваг W (розмір D х M)
    N, D = inputs.shape
    M = outputs.shape[1]
    # ініціалізуємо матрицю ваг нулями
    W = np.zeros((D, M))
    
    #перевірка лінійної залежності
    rank = np.linalg.matrix_rank(inputs)
    if rank < N:
        print("Увага!!!! вхідні вектори лінійно залежні, можливі проблеми з адаптацією ваг!")
    
    #НАВЧАННЯ
    for i in range(N):
        x = inputs[i]       # вхідний вектор образ (розмір D)
        y = outputs[i]      # його бажаний вихід (розмір M)
        # Оновлюємо ваги: W += n * outer(x, y)
        for j in range(D):
            for k in range(M):
                W[j][k] += lr * x[j] * y[k]
    return W

def predict_hebb(W, x):
    #Обчислення виходу мережі для вхідного вектора x
#W - матриця ваг
#Повернення вихідного вектору розміру M
    return np.dot(x, W)
