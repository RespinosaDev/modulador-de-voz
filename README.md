# Modulador de voz

Aplicación de escritorio para cambiar y analizar la voz. Se carga un audio y se le puede cambiar el tono o la velocidad, ponerle efectos (robot, susurro), añadirle o quitarle ruido y guardarlo en otro formato. También muestra las gráficas del análisis que vimos en clase: energía, pitch, LPC y formantes, flujo glotal y cepstrum.

Es el proyecto de la asignatura *Biometría de la Voz* (Ingeniería Informática, UPM). Lo hicimos entre dos personas.

![Interfaz](docs/img/interfaz_comparacion.png)

## Herramientas

Python, NumPy, SciPy, Matplotlib, Tkinter, soundfile y sounddevice.

## Cómo funciona

El audio se divide en tramas y sobre ellas se calcula todo el análisis. El tono se cambia con TD-PSOLA o con phase vocoder, y la velocidad con phase vocoder. Los efectos de robot y susurro se hacen con síntesis LPC, y el ruido se quita con sustracción espectral. Cada análisis tiene su botón en la interfaz y se puede hacer sobre la voz original o sobre la modificada.

## Requisitos

- Python 3.10 o superior
- Las dependencias de `requirements.txt`

## Resultados

Probado con vocales sintéticas, de las que se conocen el pitch y los formantes: los valores calculados coinciden con los reales y el cambio de semitonos da el tono esperado.
