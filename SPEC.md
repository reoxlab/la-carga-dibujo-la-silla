# SPEC interno — la-carga-dibujo-la-silla «La carga dibujó la silla»

- Fecha: vie 28 may 2027, 19:00 CST (desplazado por la Semana de sonidos).
- Estado: agendado-con-SPEC, sin construir. Aprobado por Francisco 2026-12-15 («Agenda la silla con JAX-FEM»).
- Referencia interna (solo aquí, sin crédito público ni leyenda en vídeo/textos): reel https://www.instagram.com/reel/DfP8DsgOZQT/ — silla por optimización topológica en IMPLICIT, bloque macizo sin patas, 88,3 → 13,4 dm³ (−85 % de material). No usamos IMPLICIT ni copiamos su geometría: simulación propia con JAX-FEM en Magi.

## Idea
Nadie dibuja las patas: se parte de un bloque macizo con la silueta de una silla (asiento y respaldo, sin patas), se declara dónde te sientas, dónde te recuestas y dónde toca el suelo, y la optimización topológica retira el material que no trabaja. El camino de carga más rígido del asiento al suelo sobrevive y las patas crecen solas, iteración a iteración, en movimiento.

## Modelo (JAX-FEM en Magi)
- Dominio de diseño propio: bloque en forma de silla, dimensiones declaradas en pantalla (asiento ~0,45 m de alto, respaldo ~0,45 m sobre el asiento; ajustar al construir y declarar los valores reales usados).
- Cargas: presión/fuerza distribuida sobre el asiento (peso de una persona, declarado en N) y empuje horizontal sobre el respaldo; apoyos fijos en la base (contacto con el suelo).
- Optimización topológica con JAX-FEM (elasticidad lineal, SIMP o el esquema del demo de la viga ya portado: `Problem` + `ad_wrapper` + MMA), fracción de volumen objetivo declarada, malla y número de iteraciones reales en pantalla.
- Citar la herramienta en pantalla y en docs: «Simulado con JAX-FEM». Todo en español y métrico; 1080×1920, 30 fps, 45–48 s; logo v2 circuito dorado en cabecera; tarjeta de suscripción solo al final; música propia CC0 (variante por slug).

## Esqueleto (guía de marca §2.3)
- Gancho 0–3 s: el bloque macizo ya adelgazándose en movimiento + pregunta con promesa («¿Quién dibujó estas patas? Nadie: la carga. Te enseño cuánto material sobraba.»).
- Desarrollo: bloque inicial con cargas y apoyos marcados; iteraciones de la optimización en movimiento, el material inútil se desvanece y las patas aparecen; volumen y cumplimiento en vivo por iteración.
- Bucle abierto breve al entrar al contraste: «y fíjate en dónde NO quitó material» — el contraste lo cumple: bloque macizo contra silla optimizada bajo la misma carga, con el camino de carga asiento→suelo marcado.
- Código breve a mitad (1–6 líneas clave fijas, letra grande): definición de cargas/apoyos y llamada al optimizador, con malla y parámetros reales; archivo completo en el repo, enlazado en descripción.

## Cifras medidas (por código, sin inflar)
- Volumen inicial del bloque (dm³) y volumen final de la silla optimizada (dm³), medidos de la malla/densidades finales; % de material retirado = 1 − V_final/V_inicial, calculado, no prometido de antemano (el −85 % es del referente, no nuestro).
- Cumplimiento (compliance) inicial y final de la corrida, con unidades y factor de mejora si aplica.
- Fracción de volumen objetivo vs alcanzada, número de iteraciones y tamaño de malla (elementos y grados de libertad) reales de la corrida.
- Verificación: la estructura final soporta las cargas declaradas en una corrida de comprobación (desplazamiento máximo en el asiento, en mm).

## Construcción (cuando toque, en Magi)
- JAX-FEM en Magi reutilizando el porteo del demo de optimización topológica (viga 41/41) adaptado a la geometría de silla; render en Python de las iteraciones guardadas.
- Tests: volumen final/inicial coherente con la fracción objetivo (±tolerancia declarada), cumplimiento decreciente, estructura final conectada asiento→suelo (sin islas flotantes en el umbral de densidad usado para el render).
- Repos: Gitea privado fpena/la-carga-dibujo-la-silla y GitHub público reoxlab/la-carga-dibujo-la-silla (dev por defecto, nunca push a main).
- Publicación: 5 redes sincronizadas 19:00 CST (FB Página «Reox Lab», IG, Threads, YT @reoxlab, X ≤280 caracteres) + TikTok en tanda posterior. Programar FB/YT/X el vie 30 abr 2027.
