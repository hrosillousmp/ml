"""Función y clase de prueba para sumar dos valores.

Este archivo contiene:
- la función `sumar(a, b)`
- la clase `ProbadorSuma` con método `ejecutar()` que imprime el resultado
- un bloque `if __name__ == '__main__'` con ejemplos de uso
"""

def sumar(a, b):
	"""Devuelve la suma de dos números.

	Parámetros:
	- a: número
	- b: número
	"""
	return a + b


class ProbadorSuma:
	"""Clase para probar la función `sumar` con dos valores.

	Ejemplo:
		p = ProbadorSuma(2, 3)
		p.ejecutar()  # imprime el resultado
	"""

	def __init__(self, a, b):
		self.a = a
		self.b = b

	def ejecutar(self):
		resultado = sumar(self.a, self.b)
		print(f"Resultado de sumar {self.a} + {self.b} = {resultado}")
		return resultado


if __name__ == "__main__":
	# Ejemplo de uso directo de la función
	a = 3
	b = 5
	print("Usando la función directamente:")
	print(f"{a} + {b} = {sumar(a, b)}")

	# Ejemplo de uso de la clase probadora
	print("\nUsando la clase probadora:")
	probador = ProbadorSuma(a, b)
	probador.ejecutar()

