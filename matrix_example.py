from typing import List
import functional_matrix as fm
from oop_matrix import Matrix

def demonstrate_functional_matrix() -> None:
    """Демонстрация функциональной реализации матриц"""
    print("=== Функциональная реализация матриц ===")
    
    # Создание матриц
    A = [[1, 2, 3],
         [4, 5, 6]]
    
    B = [[7, 8, 9],
         [10, 11, 12]]
    
    C = [[1, 2],
         [3, 4],
         [5, 6]]
    
    print("\n1. Матрица A:")
    print(fm.matrix_to_string(A))
    print(f"Размер: {fm.matrix_size(A)}")
    
    print("\n2. Матрица B:")
    print(fm.matrix_to_string(B))
    
    # Сложение матриц
    print("\n3. Сложение A + B:")
    A_plus_B = fm.matrix_add(A, B)
    if A_plus_B:
        print(fm.matrix_to_string(A_plus_B))
    
    # Умножение матриц
    print("\n4. Умножение A * C:")
    A_times_C = fm.matrix_multiply(A, C)
    if A_times_C:
        print(fm.matrix_to_string(A_times_C))
    
    # Умножение на скаляр
    print("\n5. Умножение A на скаляр 2:")
    A_scaled = fm.matrix_scalar_multiply(A, 2)
    print(fm.matrix_to_string(A_scaled))
    
    # Транспонирование
    print("\n6. Транспонирование A:")
    A_transposed = fm.matrix_transpose(A)
    print(fm.matrix_to_string(A_transposed))
    
    # Определитель
    print("\n7. Определитель квадратной матрицы:")
    D = [[4, 7],
         [2, 6]]
    det_D = fm.matrix_determinant(D)
    print(f"Матрица D: {D}")
    print(f"Определитель D: {det_D}")
    
    # Проверка равенства
    print("\n8. Проверка равенства матриц:")
    print(f"A == A: {fm.matrix_equals(A, A)}")
    print(f"A == B: {fm.matrix_equals(A, B)}")


def demonstrate_oop_matrix() -> None:
    """Демонстрация ООП реализации матриц"""
    print("\n=== ООП реализация матриц ===")
    
    # Создание матриц
    m1 = Matrix([[1, 2, 3],
                 [4, 5, 6]])
    
    m2 = Matrix([[7, 8, 9],
                 [10, 11, 12]])
    
    m3 = Matrix([[1, 2],
                 [3, 4],
                 [5, 6]])
    
    print("\n1. Матрица m1:")
    print(m1)
    print(f"Размер: {m1.shape}")
    print(f"Элемент (0,1): {m1[0, 1]}")
    
    print("\n2. Матрица m2:")
    print(m2)
    
    # Сложение матриц
    print("\n3. Сложение m1 + m2:")
    m1_plus_m2 = m1 + m2
    print(m1_plus_m2)
    
    # Вычитание матриц
    print("\n4. Вычитание m2 - m1:")
    m2_minus_m1 = m2 - m1
    print(m2_minus_m1)
    
    # Умножение матриц
    print("\n5. Умножение m1 * m3:")
    m1_times_m3 = m1 * m3
    print(m1_times_m3)
    
    # Умножение на скаляр
    print("\n6. Умножение m1 на скаляр 2:")
    m1_scaled = m1 * 2
    print(m1_scaled)
    
    print("\n7. Умножение скаляра 3 на m1:")
    m1_scaled_right = 3 * m1
    print(m1_scaled_right)
    
    # Транспонирование
    print("\n8. Транспонирование m1:")
    m1_transposed = m1.transpose()
    print(m1_transposed)
    
    print("\n9. Транспонирование через свойство .T:")
    print(m1.T)
    
    # Определитель
    print("\n10. Определитель квадратной матрицы:")
    m4 = Matrix([[4, 7],
                 [2, 6]])
    print(f"Матрица m4: {m4}")
    print(f"Определитель m4: {m4.determinant()}")
    
    # Единичная матрица
    print("\n11. Единичная матрица 3x3:")
    identity = Matrix.identity(3)
    print(identity)
    
    # Проверка равенства
    print("\n12. Проверка равенства матриц:")
    print(f"m1 == m1: {m1 == m1}")
    print(f"m1 == m2: {m1 == m2}")
    
    # Деление на скаляр
    print("\n13. Деление матрицы на скаляр:")
    m5 = Matrix([[2.0, 4.0],
                 [6.0, 8.0]])
    m5_divided = m5 / 2.0
    print(m5_divided)


def compare_operations() -> None:
    """Сравнение операций между двумя реализациями"""
    print("\n=== Сравнение операций ===")
    
    # Тестовые данные
    data1 = [[1, 2], [3, 4]]
    data2 = [[5, 6], [7, 8]]
    
    # Функциональная реализация
    print("Функциональная реализация:")
    result_add_func = fm.matrix_add(data1, data2)
    result_mul_func = fm.matrix_multiply(data1, data2)
    result_trans_func = fm.matrix_transpose(data1)
    
    print(f"Сложение: {result_add_func}")
    print(f"Умножение: {result_mul_func}")
    print(f"Транспонирование: {result_trans_func}")
    
    # ООП реализация
    print("\nООП реализация:")
    m1 = Matrix(data1)
    m2 = Matrix(data2)
    
    result_add_oop = m1 + m2
    result_mul_oop = m1 * m2
    result_trans_oop = m1.transpose()
    
    print(f"Сложение: {result_add_oop}")
    print(f"Умножение: {result_mul_oop}")
    print(f"Транспонирование: {result_trans_oop}")
    
    # Проверка эквивалентности
    print("\nПроверка эквивалентности результатов:")
    print(f"Сложение одинаково: {fm.matrix_equals(result_add_func, result_add_oop.to_list())}")
    print(f"Умножение одинаково: {fm.matrix_equals(result_mul_func, result_mul_oop.to_list())}")
    print(f"Транспонирование одинаково: {fm.matrix_equals(result_trans_func, result_trans_oop.to_list())}")


if __name__ == "__main__":
    demonstrate_functional_matrix()
    demonstrate_oop_matrix()
    compare_operations()