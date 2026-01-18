from typing import TypeVar, List, Optional, Union, Tuple, overload
from copy import deepcopy
import math

T = TypeVar('T', int, float)

class Matrix(Generic[T]):
    """Математическая матрица"""
    
    def __init__(self, data: Union[List[List[T]], int, Tuple[int, int]], 
                 default_value: T = 0) -> None:
        """
        Инициализация матрицы
        
        Args:
            data: Либо список списков, либо количество строк (если int),
                  либо кортеж (rows, cols)
            default_value: Значение по умолчанию при создании пустой матрицы
        """
        if isinstance(data, list):
            # Проверка, что все строки одинаковой длины
            if data:
                cols = len(data[0])
                if not all(len(row) == cols for row in data):
                    raise ValueError("Все строки матрицы должны иметь одинаковую длину")
            self._data: List[List[T]] = deepcopy(data)
        elif isinstance(data, tuple) and len(data) == 2:
            rows, cols = data
            self._data = [[default_value for _ in range(cols)] for _ in range(rows)]
        elif isinstance(data, int):
            self._data = [[default_value for _ in range(data)] for _ in range(data)]
        else:
            raise TypeError("Неверный тип данных для инициализации матрицы")
    
    @property
    def rows(self) -> int:
        """Количество строк"""
        return len(self._data)
    
    @property
    def cols(self) -> int:
        """Количество столбцов"""
        return len(self._data[0]) if self._data else 0
    
    @property
    def shape(self) -> Tuple[int, int]:
        """Размерность матрицы (строки, столбцы)"""
        return (self.rows, self.cols)
    
    def __getitem__(self, index: Union[int, Tuple[int, int]]) -> Union[T, List[T]]:
        """Получить элемент или строку матрицы"""
        if isinstance(index, tuple):
            i, j = index
            return self._data[i][j]
        return self._data[index]
    
    def __setitem__(self, index: Union[int, Tuple[int, int]], value: T) -> None:
        """Установить элемент матрицы"""
        if isinstance(index, tuple):
            i, j = index
            self._data[i][j] = value
        else:
            raise TypeError("Для установки значения используйте кортеж (i, j)")
    
    def __add__(self, other: 'Matrix[T]') -> 'Matrix[T]':
        """Сложение матриц"""
        if self.shape != other.shape:
            raise ValueError("Матрицы должны иметь одинаковые размеры для сложения")
        
        result = Matrix((self.rows, self.cols), 0)
        for i in range(self.rows):
            for j in range(self.cols):
                result[i, j] = self[i, j] + other[i, j]
        
        return result
    
    def __sub__(self, other: 'Matrix[T]') -> 'Matrix[T]':
        """Вычитание матриц"""
        if self.shape != other.shape:
            raise ValueError("Матрицы должны иметь одинаковые размеры для вычитания")
        
        result = Matrix((self.rows, self.cols), 0)
        for i in range(self.rows):
            for j in range(self.cols):
                result[i, j] = self[i, j] - other[i, j]
        
        return result
    
    @overload
    def __mul__(self, other: T) -> 'Matrix[T]': ...
    
    @overload
    def __mul__(self, other: 'Matrix[T]') -> 'Matrix[T]': ...
    
    def __mul__(self, other: Union[T, 'Matrix[T]']) -> 'Matrix[T]':
        """Умножение матрицы на скаляр или на другую матрицу"""
        if isinstance(other, (int, float)):
            # Умножение на скаляр
            result = Matrix((self.rows, self.cols), 0)
            for i in range(self.rows):
                for j in range(self.cols):
                    result[i, j] = self[i, j] * other
            return result
        elif isinstance(other, Matrix):
            # Умножение матриц
            if self.cols != other.rows:
                raise ValueError(
                    f"Количество столбцов первой матрицы ({self.cols}) должно "
                    f"равняться количеству строк второй матрицы ({other.rows})"
                )
            
            result = Matrix((self.rows, other.cols), 0)
            for i in range(self.rows):
                for j in range(other.cols):
                    for k in range(self.cols):
                        result[i, j] += self[i, k] * other[k, j]
            
            return result
        else:
            raise TypeError(f"Неподдерживаемый тип для умножения: {type(other)}")
    
    def __rmul__(self, other: T) -> 'Matrix[T]':
        """Умножение скаляра на матрицу (справа)"""
        return self * other
    
    @overload
    def __truediv__(self, other: T) -> 'Matrix[float]': ...
    
    def __truediv__(self, other: T) -> 'Matrix[float]':
        """Деление матрицы на скаляр"""
        if isinstance(other, (int, float)):
            result = Matrix((self.rows, self.cols), 0.0)
            for i in range(self.rows):
                for j in range(self.cols):
                    result[i, j] = self[i, j] / other
            return result
        else:
            raise TypeError(f"Неподдерживаемый тип для деления: {type(other)}")
    
    def transpose(self) -> 'Matrix[T]':
        """Транспонирование матрицы"""
        result = Matrix((self.cols, self.rows), 0)
        for i in range(self.rows):
            for j in range(self.cols):
                result[j, i] = self[i, j]
        return result
    
    @property
    def T(self) -> 'Matrix[T]':
        """Свойство для транспонирования (как в numpy)"""
        return self.transpose()
    
    def determinant(self) -> Optional[T]:
        """Вычисление определителя матрицы"""
        if self.rows != self.cols:
            return None
        
        n = self.rows
        
        if n == 1:
            return self[0, 0]
        elif n == 2:
            return self[0, 0] * self[1, 1] - self[0, 1] * self[1, 0]
        elif n == 3:
            # Правило Саррюса для матрицы 3x3
            return (self[0, 0] * self[1, 1] * self[2, 2] +
                    self[0, 1] * self[1, 2] * self[2, 0] +
                    self[0, 2] * self[1, 0] * self[2, 1] -
                    self[0, 2] * self[1, 1] * self[2, 0] -
                    self[0, 0] * self[1, 2] * self[2, 1] -
                    self[0, 1] * self[1, 0] * self[2, 2])
        else:
            # Рекурсивное вычисление через миноры
            det = 0
            for j in range(n):
                minor_data = []
                for i in range(1, n):
                    row = []
                    for k in range(n):
                        if k != j:
                            row.append(self[i, k])
                    minor_data.append(row)
                
                minor = Matrix(minor_data)
                minor_det = minor.determinant()
                if minor_det is not None:
                    sign = 1 if j % 2 == 0 else -1
                    det += sign * self[0, j] * minor_det
            
            return det
    
    def __eq__(self, other: object) -> bool:
        """Проверка равенства матриц"""
        if not isinstance(other, Matrix):
            return False
        
        if self.shape != other.shape:
            return False
        
        for i in range(self.rows):
            for j in range(self.cols):
                if self[i, j] != other[i, j]:
                    return False
        
        return True
    
    def __str__(self) -> str:
        """Строковое представление матрицы"""
        if self.rows == 0:
            return "Matrix([])"
        
        rows_str = []
        for i in range(self.rows):
            row_str = "[" + ", ".join(f"{self[i, j]:6.2f}" if isinstance(self[i, j], float) 
                                     else f"{self[i, j]:6}" for j in range(self.cols)) + "]"
            rows_str.append(row_str)
        
        return "Matrix([\n" + ",\n".join(rows_str) + "\n])"
    
    def __repr__(self) -> str:
        """Представление для отладки"""
        return f"Matrix({self._data})"
    
    def to_list(self) -> List[List[T]]:
        """Преобразовать матрицу в список списков"""
        return deepcopy(self._data)
    
    @classmethod
    def identity(cls, n: int) -> 'Matrix[int]':
        """Создать единичную матрицу размера n x n"""
        result = cls((n, n), 0)
        for i in range(n):
            result[i, i] = 1
        return result
    
    @classmethod
    def zeros(cls, shape: Tuple[int, int]) -> 'Matrix[int]':
        """Создать нулевую матрицу заданного размера"""
        return cls(shape, 0)
    
    @classmethod
    def ones(cls, shape: Tuple[int, int]) -> 'Matrix[int]':
        """Создать матрицу из единиц заданного размера"""
        return cls(shape, 1)