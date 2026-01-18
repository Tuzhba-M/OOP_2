from typing import TypeVar, List, Optional, Union, Tuple
from copy import deepcopy
import math

T = TypeVar('T', int, float)

MatrixType = List[List[T]]

def create_matrix(rows: int, cols: int, default_value: T = 0) -> MatrixType[T]:
    """Создать матрицу заданного размера"""
    return [[default_value for _ in range(cols)] for _ in range(rows)]

def matrix_from_list(data: List[List[T]]) -> MatrixType[T]:
    """Создать матрицу из списка списков"""
    return deepcopy(data)

def matrix_rows(matrix: MatrixType[T]) -> int:
    """Количество строк матрицы"""
    return len(matrix)

def matrix_cols(matrix: MatrixType[T]) -> int:
    """Количество столбцов матрицы"""
    return len(matrix[0]) if matrix else 0

def matrix_size(matrix: MatrixType[T]) -> Tuple[int, int]:
    """Размер матрицы (строки, столбцы)"""
    return (matrix_rows(matrix), matrix_cols(matrix))

def are_matrices_compatible_for_addition(a: MatrixType[T], b: MatrixType[T]) -> bool:
    """Проверка совместимости матриц для сложения"""
    return matrix_size(a) == matrix_size(b)

def are_matrices_compatible_for_multiplication(a: MatrixType[T], b: MatrixType[T]) -> bool:
    """Проверка совместимости матриц для умножения"""
    return matrix_cols(a) == matrix_rows(b)

def matrix_add(a: MatrixType[T], b: MatrixType[T]) -> Optional[MatrixType[T]]:
    """Сложение двух матриц"""
    if not are_matrices_compatible_for_addition(a, b):
        return None
    
    rows = matrix_rows(a)
    cols = matrix_cols(a)
    result = create_matrix(rows, cols, 0)
    
    for i in range(rows):
        for j in range(cols):
            result[i][j] = a[i][j] + b[i][j]
    
    return result

def matrix_multiply(a: MatrixType[T], b: MatrixType[T]) -> Optional[MatrixType[T]]:
    """Умножение двух матриц"""
    if not are_matrices_compatible_for_multiplication(a, b):
        return None
    
    rows_a = matrix_rows(a)
    cols_a = matrix_cols(a)
    cols_b = matrix_cols(b)
    result = create_matrix(rows_a, cols_b, 0)
    
    for i in range(rows_a):
        for j in range(cols_b):
            for k in range(cols_a):
                result[i][j] += a[i][k] * b[k][j]
    
    return result

def matrix_scalar_multiply(matrix: MatrixType[T], scalar: T) -> MatrixType[T]:
    """Умножение матрицы на скаляр"""
    rows = matrix_rows(matrix)
    cols = matrix_cols(matrix)
    result = create_matrix(rows, cols, 0)
    
    for i in range(rows):
        for j in range(cols):
            result[i][j] = matrix[i][j] * scalar
    
    return result

def matrix_transpose(matrix: MatrixType[T]) -> MatrixType[T]:
    """Транспонирование матрицы"""
    rows = matrix_rows(matrix)
    cols = matrix_cols(matrix)
    result = create_matrix(cols, rows, 0)
    
    for i in range(rows):
        for j in range(cols):
            result[j][i] = matrix[i][j]
    
    return result

def matrix_determinant(matrix: MatrixType[T]) -> Optional[T]:
    """Вычисление определителя матрицы"""
    rows = matrix_rows(matrix)
    cols = matrix_cols(matrix)
    
    if rows != cols:
        return None
    
    if rows == 1:
        return matrix[0][0]
    elif rows == 2:
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    elif rows == 3:
        # Правило Саррюса для матрицы 3x3
        return (matrix[0][0] * matrix[1][1] * matrix[2][2] +
                matrix[0][1] * matrix[1][2] * matrix[2][0] +
                matrix[0][2] * matrix[1][0] * matrix[2][1] -
                matrix[0][2] * matrix[1][1] * matrix[2][0] -
                matrix[0][0] * matrix[1][2] * matrix[2][1] -
                matrix[0][1] * matrix[1][0] * matrix[2][2])
    else:
        # Рекурсивное вычисление через миноры
        det = 0
        for j in range(cols):
            minor = create_matrix(rows - 1, cols - 1, 0)
            for i in range(1, rows):
                col_index = 0
                for k in range(cols):
                    if k != j:
                        minor[i-1][col_index] = matrix[i][k]
                        col_index += 1
            
            minor_det = matrix_determinant(minor)
            if minor_det is not None:
                sign = 1 if j % 2 == 0 else -1
                det += sign * matrix[0][j] * minor_det
        
        return det

def matrix_equals(a: MatrixType[T], b: MatrixType[T]) -> bool:
    """Проверка равенства двух матриц"""
    if matrix_size(a) != matrix_size(b):
        return False
    
    rows = matrix_rows(a)
    cols = matrix_cols(a)
    
    for i in range(rows):
        for j in range(cols):
            if a[i][j] != b[i][j]:
                return False
    
    return True

def matrix_to_string(matrix: MatrixType[T]) -> str:
    """Преобразование матрицы в строку"""
    rows = matrix_rows(matrix)
    if rows == 0:
        return "[]"
    
    cols = matrix_cols(matrix)
    result = []
    for i in range(rows):
        row_str = "[" + ", ".join(f"{matrix[i][j]:6.2f}" if isinstance(matrix[i][j], float) 
                                 else f"{matrix[i][j]:6}" for j in range(cols)) + "]"
        result.append(row_str)
    
    return "[\n" + ",\n".join(result) + "\n]"