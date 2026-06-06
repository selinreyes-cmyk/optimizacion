import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sympy import symbols, sympify, diff, lambdify

st.title("Proyecto Métodos de Optimización")

st.markdown("## Optimización Numérica Multivariable")

st.markdown(
    "Esta aplicación permite comparar distintos métodos de optimización."
)
# --------------------------------
# INPUTS
# --------------------------------

funcion_texto = st.sidebar.text_input(
    "Función objetivo",
    "x**2 + y**2"
)

metodo = st.sidebar.selectbox(
    "Método",
    [
        "Gradiente",
        "Newton",
        "Gradiente Conjugado"
    ]
)

x0_texto = st.sidebar.text_input(
    "Punto inicial",
    "5,5"
)

tolerancia = st.sidebar.number_input(
    "Tolerancia",
    value=0.0001,
    format="%.6f"
)

max_iter = st.sidebar.number_input(
    "Máximo de iteraciones",
    value=100
)

alpha = st.sidebar.number_input(
    "Alpha",
    value=0.001,
    format="%.4f"
)

# --------------------------------
# BOTÓN
# --------------------------------

if st.button("Ejecutar"):

    # Variables simbólicas
    x, y = symbols('x y')

    # Convertir función
    f = sympify(funcion_texto)

    # Gradientes
    dfdx = diff(f, x)
    dfdy = diff(f, y)

    # Funciones numéricas
    f_num = lambdify((x, y), f)

    dfdx_num = lambdify((x, y), dfdx)
    dfdy_num = lambdify((x, y), dfdy)

    # Punto inicial
    punto = np.array(
        [float(i) for i in x0_texto.split(",")],
        dtype=float
    )


    errores = []

    st.write(f"Método seleccionado: {metodo}")
    # --------------------------------
    # MÉTODO DEL GRADIENTE
    # --------------------------------

    direccion = np.zeros(2)

    gradiente_anterior = np.zeros(2)

    for i in range(int(max_iter)):

        gradiente = np.array([
            dfdx_num(punto[0], punto[1]),
            dfdy_num(punto[0], punto[1])
        ])

        if np.any(np.isnan(gradiente)):

            st.error("El gradiente explotó. Reduce alpha.")

            st.stop()

            break

        error = np.linalg.norm(gradiente)

        valor_actual = f_num(punto[0], punto[1])

        errores.append(error)

        if len(errores) > 1:

            if errores[-1] > errores[-2]:

                alpha = alpha * 0.5

        if error < tolerancia:
            break

        if metodo == "Gradiente":

            punto = punto - alpha * gradiente

        elif metodo == "Newton":

            hxx = diff(dfdx, x)
            hyy = diff(dfdy, y)

            hxx_num = lambdify((x, y), hxx)
            hyy_num = lambdify((x, y), hyy)

            hessiana = np.array([
                [hxx_num(punto[0], punto[1]), 0],
                [0, hyy_num(punto[0], punto[1])]
            ])

            punto = punto - np.linalg.inv(hessiana) @ gradiente

        elif metodo == "Gradiente Conjugado":

            beta = np.dot(gradiente, gradiente) / (
                np.dot(gradiente_anterior, gradiente_anterior) + 1e-8
            )

            direccion = -gradiente + beta * direccion

            punto = punto + alpha * direccion

            gradiente_anterior = gradiente.copy()
    # --------------------------------
    # RESULTADOS
    # --------------------------------

    st.subheader("Resultados")

    st.success(f"Punto mínimo encontrado: {punto}")

    valor = f_num(punto[0], punto[1])

    st.metric("Valor mínimo", f"{valor:.6f}")

    st.metric("Iteraciones", i)

    st.metric("Error final", f"{error:.6f}")

    # --------------------------------
    # GRÁFICO
    # --------------------------------

    fig, ax = plt.subplots()

    ax.plot(errores, linewidth=3)

    ax.set_xlabel("Iteración")

    ax.set_ylabel("Error")

    ax.set_title("Convergencia del Método")

    ax.grid(True)

    st.pyplot(fig)