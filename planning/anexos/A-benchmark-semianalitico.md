# Anexo A. Benchmark semianalítico de la placa con taladro

[← Índice del plan](../README.md) · Usado en: [01 Fundamentos](../01-fundamentos-comunes.md), [03 Fase 1](../03-fase1-optimizacion.md), [05 Fase 3](../05-fase3-crecimiento-de-grieta.md), [07 Validación](../07-validacion-y-pruebas.md)

> **Revisado el 7 y el 8 de diciembre de 2026.** El día 7 el factor de intensidad de tensiones pasó a salir de la tabla de Newman (1971) y no de un ajuste escrito de memoria, y se añadieron la energía de Abaqus leída de los ODB del ejemplo 1 y las medidas de la malla real ([Anexo B](B-comprobaciones-7-diciembre.md)). El día 8 la corrección de ancho finito pasó a llevar dos factores, después de contrastarla con otra tabla del mismo informe, y el prototipo de `'crossing'` se reescribió dos veces, una por ronda de revisión ([Anexo C](C-revisiones-8-diciembre.md)). Las cifras del modelo cambiaron el día 7 y con la primera ronda del día 8; la segunda ronda no las ha movido.

## A.1 Para qué sirve

Es un modelo cerrado del problema de los ejemplos 1 y 2 que se evalúa en microsegundos y sin Abaqus. En el plan cumple tres funciones:

1. **Comprobación exploratoria.** A igual longitud, el factor acoplado del modelo queda a un 0.4 % del de Abaqus en los tres puntos de que se dispone. Sólo en $L=3.5$ se conocen las dos componentes de Abaqus: ahí manda la tensión y la energía liberada del modelo queda a un 0.8 %, a falta de comprobar la energía artificial de los elementos. Da el orden de magnitud y la forma de las curvas.
2. **Banco de pruebas de optimizadores.** Permite comparar estrategias de optimización contando evaluaciones, sin gastar análisis de elementos finitos ni licencia.
3. **Anticipo de la Fase 3.** Da la tasa de liberación de energía diferencial tras el salto, que decide si la grieta sigue creciendo.

No sustituye a la validación en Abaqus: es una aproximación de placa infinita con dos correcciones de placa finita.

## A.2 Datos del problema

Leídos directamente de `samples/sample1_OpenHoleCrackFixed/OpenHoleLongDEF-fmesh-00.inp` y de `example1.py` / `example2.py`:

| Dato | Valor | Origen |
|---|---|---|
| Dominio modelado | $x\in[0,10]$, $y\in[-20,20]$ (media placa) | coordenadas nodales |
| Taladro | circular, $R=1$, centrado en el origen | radio mínimo nodal |
| Malla | 163 751 nodos, 162 866 elementos `CPS4R`, espesor 1. Tamaño junto a la grieta en el apartado A.8 | `*Element`, `*Solid Section` |
| Material | $E=70000$, $\nu=0.33$, tensión plana | `*Elastic` |
| Carga de referencia ($t=1$) | $u_y=\delta=0.01$ en $y=+20$ (`Set-3`) | `*Boundary` |
| Apoyos | $u_y=0$ en $y=-20$ (`Set-2`, YSYMM), $u_x=0$ en $x=0$ (`Set-1`, XSYMM) | `*Boundary` |
| Fractura | $\sigma_c=70$, $G_c=0.4$ | `example*.py` |
| Grieta candidata | de $(1,0)$ a $(1+l,0)$ | `example*.py` |

Dos consecuencias del modelo que conviene tener presentes:

- La condición de simetría en $x=0$ hace que el modelo represente **dos grietas simétricas**, una a cada lado del taladro. La energía liberada y la longitud disipada se duplican a la vez, de modo que el factor energético no cambia; pero el modelo no puede representar el inicio por un solo lado.
- El espesor es 1, por lo que `DE = Gc * l` es correcto aquí. Con otro espesor la energía disipada debería multiplicarse por él (ver [Fase 2](../04-fase2-generalizacion.md)).

## A.3 Modelo

**Tensión remota.** Con desplazamiento impuesto, la tensión remota de la placa sin grieta es

$$\sigma_0=\frac{E\,\delta}{H\,(1+\kappa)},\qquad \kappa=\frac{3\pi R^2}{2\,b\,H},$$

con $H=40$ y $b=10$. El término $\kappa$ es el aumento de flexibilidad que introduce el taladro: un taladro circular en una placa a tracción uniaxial en tensión plana añade una energía $\frac{\sigma^2}{2E}\,3\pi R^2$ a carga fija, y en la media placa corresponde la mitad. Resulta $\sigma_0=17.296$ y una energía elástica de la media placa $U_0=\tfrac12\sigma_0\,b\,\delta=0.86481$. Abaqus da 0.86469 para el modelo sin grieta: la diferencia es del 0.01 %.

**Tensiones sin grieta en el ligamento** (solución de Kirsch, reescalada para que su resultante equilibre la carga remota). La integral del reescalado es cerrada:

$$\sigma_{yy}(x,0)=c_w\,\sigma_0\left[1+\frac{R^2}{2x^2}+\frac{3R^4}{2x^4}\right],\qquad c_w=\frac{b}{b-\dfrac{R^2}{2b}-\dfrac{R^4}{2b^3}}=\frac{10}{9.9495}=1.00508 .$$

**Factor de intensidad de tensiones** de dos grietas simétricas de longitud $a$, medida desde el borde, que emanan de un taladro circular, con una corrección de ancho finito de dos factores:

$$K_I(a)=\sigma_0\sqrt{\pi a}\;F\!\left(\frac{a}{R}\right)\sqrt{\sec\frac{\pi R}{2b}\;\sec\frac{\pi(R+a)}{2b}} .$$

$F$ sale de la tabla de [Newman (1971)](../10-referencias.md#newman1971), calculada por colocación en el contorno para tracción uniaxial. La tabla da $F_N$ con $K=\sigma\sqrt{\pi(R+a)}\,F_N$; aquí se usa $F=F_N\sqrt{(R+a)/a}$. Va de $a/R=0.01$ a $a/R=3$.

Entre los puntos de la tabla se interpola el cociente entre la tabla y el ajuste cerrado

$$F_{aj}(s)=\tfrac12(3-s)\left[1+1.243\,(1-s)^3\right],\qquad s=\frac{a}{R+a},$$

que tiene los dos límites exactos: $F(0)=3\times1.1215$, grieta de borde en un campo de tensión $3\sigma_0$, y $F(1)=1$, grieta central larga. Ese cociente vale 1 en los dos extremos y se aparta menos de un 2.2 % entre medias. Para $a/R>3$ se lleva a 1 de forma lineal en $s$.

La versión anterior del anexo usaba $F_{aj}$ directamente, escrito de memoria como la fórmula del manual de [Tada, Paris e Irwin (2000)](../10-referencias.md#tada2000). No se ha podido comprobar que sea la fórmula impresa. Frente a la tabla se desvía así:

| $a/R$ | 0.02 | 0.10 | 0.15 | 0.30 | 0.50 | 0.80 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| Tabla de Newman | 3.224 | 2.786 | 2.581 | 2.156 | 1.833 | 1.574 | 1.472 | 1.324 | 1.244 | 1.164 |
| Ajuste cerrado | 3.236 | 2.813 | 2.607 | 2.168 | 1.824 | 1.550 | 1.444 | 1.295 | 1.220 | 1.147 |
| Diferencia | +0.4 % | +1.0 % | +1.0 % | +0.5 % | −0.5 % | −1.5 % | −1.9 % | −2.1 % | −1.9 % | −1.4 % |

La desviación mayor, del 2 %, cae entre $a/R=1$ y 2, que es donde está el cruce de este problema. Newman indica que, en el caso que usa para estudiar la convergencia de su método, su valor queda alrededor de un 2 % por encima de la solución aproximada de [Bowie (1956)](../10-referencias.md#bowie1956).

**Corrección de ancho finito.** El segundo factor es el de una grieta central de semilongitud $R+a$. El primero recoge que el ancho finito también sube la concentración de tensiones del taladro. Los dos juntos son una especialización formal de la ecuación 62 de [Newman y Raju (1984)](../10-referencias.md#newman1984), que es el factor de ancho de un ajuste para grietas superficiales semielípticas en un taladro. En esa ecuación el argumento de la segunda secante va multiplicado por $\sqrt{a/t}$, la raíz de la profundidad de la grieta entre el semiespesor de la placa; aquí se toman dos grietas simétricas y ese cociente igual a uno, que es la grieta pasante. La condición $(R+a)/b\lt0.5$ que acompaña al ajuste, $a\lt4$ en esta placa, es la del ajuste tridimensional: sus autores no dan un rango de validez para la grieta pasante. Lo que apoya usarla aquí es el contraste que sigue. La versión anterior del anexo sólo llevaba el segundo factor.

El mismo informe de [Newman (1971)](../10-referencias.md#newman1971) permite contrastarla: su tabla VII da el factor de estas dos grietas en una placa rectangular de relación alto/ancho 2, la misma que la del ejemplo, a tracción uniforme. Dividiendo por el valor de placa infinita de la tabla I:

| $2R/W$ | $a/R$, desde el centro | Tabla VII entre placa infinita | Sólo el segundo factor | Dos factores |
|---|---|---|---|---|
| 0.25 | 1.04 | 1.084 | 1.044 (−3.7 %) | 1.086 (+0.2 %) |
| 0.25 | 1.20 | 1.094 | 1.059 (−3.2 %) | 1.102 (+0.8 %) |
| 0.25 | 1.40 | 1.118 | 1.083 (−3.2 %) | 1.127 (+0.7 %) |
| 0.25 | 2.00 | 1.235 | 1.189 (−3.7 %) | 1.237 (+0.2 %) |
| 0.25 | 2.80 | 1.551 | 1.484 (−4.3 %) | 1.544 (−0.4 %) |
| 0.25 | 3.20 | 1.879 | 1.799 (−4.3 %) | 1.872 (−0.4 %) |
| 0.50 | 1.10 | 1.464 | 1.241 (−15.3 %) | 1.476 (+0.8 %) |

En las trece filas de $2R/W=0.25$, la secante sola queda entre un 2.7 % y un 4.3 % por debajo; los dos factores, entre un 0.4 % por debajo y un 1.2 % por encima, y entre +0.2 % y +0.8 % en las siete filas con $2a/W\lt0.5$, con $a$ medida desde el centro. Con $2R/W=0.5$ ninguna fila cumple esa condición y los dos factores se separan hasta un 8.5 %. Algunos de los valores de placa infinita por los que se divide están interpolados entre puntos de la tabla I. En la placa del ejemplo $2R/W=0.1$ y el primer factor vale 1.0062 en $K_I$ y 1.0125 en $G$. El script imprime la tabla completa. La fila $2a/W=0.30$ de la tabla VII se leyó sobre la imagen de la página, porque el texto reconocido de la copia no es legible ahí.

**Energía liberada a carga muerta**, por grieta y por unidad de espesor:

$$G_P(a)=\frac{K_I(a)^2}{E},\qquad RE_P(l)=\int_0^l G_P(a)\,da .$$

**Control en desplazamiento.** Si $C_0$ es la flexibilidad sin grieta y $\Delta C(l)$ su incremento, entonces $RE_P=\tfrac12P_0^2\,\Delta C$ y, con las mordazas fijas, $RE=\tfrac12\delta^2\left(\frac1{C_0}-\frac1{C_0+\Delta C}\right)$. Eliminando $\Delta C$:

$$RE(l)=\frac{RE_P(l)}{1+RE_P(l)/U_0},\qquad G(l)=\frac{dRE}{dl}=\frac{G_P(l)}{\left(1+RE_P(l)/U_0\right)^2},\qquad U_0=\tfrac12\,\sigma_0\,b\,\delta .$$

Esta conversión es exacta para un modelo con un solo grado de libertad de carga. No convierte exactamente una placa a tracción uniforme en la placa de Abaqus, cuyas mordazas imponen un desplazamiento uniforme: son dos condiciones de contorno distintas, y se parecen menos cuanto más larga es la grieta.

**Criterio acoplado:**

$$t_{SC}(l)=\frac{\sigma_c}{\sigma_{yy}(R+l,0)},\qquad t_{EC}(l)=\sqrt{\frac{G_c\,l}{RE(l)}},\qquad t_{CC}(l)=\max\{t_{SC},t_{EC}\}.$$

Como la tensión de Kirsch decrece con $x$, el mínimo sobre el camino está en la punta candidata.

## A.4 Resultados

### Comparación con Abaqus

Referencias de Abaqus 2024. Las dos primeras están en `AGENTS.md`, sección 12. La tercera la documentaba el commit retirado `66ec51b` y se obtuvo con su código ([00](../00-contexto-y-alcance.md)):

| Caso | Longitud | Factor |
|---|---|---|
| Ejemplo 1, grieta fija | $L=3.5$ | 3.9020 |
| Ejemplo 2, ejecución del 21 de noviembre | $L=2.0303$ (mejor de 15 evaluaciones) | 3.7411 |
| Ejemplo 2, ejecución del 4 de diciembre, mismos datos | $L=2.1788$ (mejor de 15 evaluaciones) | 3.7688 |

Resultados del modelo:

| Variante del modelo | $\sigma_0$ | $l_c$ | $t_c$ | Mínimo del modelo frente al mejor valor de Abaqus (3.7411) | $t_{CC}(3.5)$ | Dif. con el ejemplo 1 |
|---|---|---|---|---|---|---|
| Placa infinita, carga muerta | 17.500 | 2.014 | 3.7272 | −0.37 % | 3.8897 | −0.31 % |
| Placa infinita, control en desplazamiento | 17.500 | 2.24 | 3.7691 | +0.75 % | 3.8897 | −0.31 % |
| Ancho finito, carga muerta | 17.296 | 1.851 | 3.7139 | −0.73 % | 3.9157 | +0.35 % |
| **Ancho finito, control en desplazamiento** | 17.296 | **2.018** | **3.7529** | +0.31 % | 3.9157 | +0.35 % |
| La anterior, sólo con el segundo factor de ancho (versión del 7 de diciembre) | 17.296 | 2.053 | 3.7600 | +0.50 % | 3.9157 | +0.35 % |
| La anterior, además con el ajuste cerrado de $F$ (versión del 4 de diciembre) | 17.296 | 2.144 | 3.7776 | +0.98 % | 3.9157 | +0.35 % |

La cuarta variante es la que corresponde físicamente al modelo de Abaqus y se toma como referencia en el resto del plan. Las dos últimas son las versiones anteriores de este anexo.

Lectura de la tabla:

- La quinta columna compara magnitudes distintas: el mínimo del modelo, en su propia longitud, con el mejor valor que encontró Abaqus, que no tiene por qué ser su mínimo. La comparación válida es a igual longitud y está en los dos apartados siguientes.
- La dispersión entre las cuatro primeras variantes, de hasta un 1.5 %, da una idea de cuánto pesan las hipótesis del modelo. No es una incertidumbre calculada.
- Las dos correcciones del modelo han movido poco la carga y bastante más la longitud: cambiar el ajuste cerrado por la tabla, un 0.5 % y un 4 %; añadir el primer factor de ancho, un 0.2 % y un 1.7 %.
- $l_c$ varía entre 1.85 y 2.24 según la variante mientras $t_c$ apenas cambia: la carga crítica es poco sensible a la longitud de salto.

### Energía del ejemplo 1, leída de los ODB

Los ODB del ejemplo 1 guardan la energía de deformación del modelo completo, `ALLSE`. Con desplazamiento impuesto, la energía liberada es la diferencia entre el modelo sin grieta y el modelo con ella ([07](../07-validacion-y-pruebas.md)). Se leyeron el 7 de diciembre sin resolver nada ([Anexo B](B-comprobaciones-7-diciembre.md)):

| Magnitud en $L=3.5$ | Abaqus | Modelo de referencia | Sólo con el segundo factor de ancho | Además con el ajuste cerrado |
|---|---|---|---|---|
| Energía sin grieta | 0.864692 | 0.864812 (+0.01 %) | igual | igual |
| Energía con grieta | 0.734194 | — | — | — |
| Energía liberada $RE$ | 0.130498 | 0.13151 (+0.78 %) | 0.13013 (−0.28 %) | 0.12674 (−2.88 %) |
| $t_{EC}=\sqrt{G_c\,L/RE}$ | 3.2754 | 3.2628 (−0.39 %) | 3.2800 (+0.14 %) | 3.3236 (+1.47 %) |
| $t_{SC}$ | 3.9020 | 3.9157 (+0.35 %) | igual | igual |

Cuatro conclusiones:

- **En el ejemplo 1 manda la tensión.** El factor tensional recalculado coincide con el valor publicado, `3.9020145683789984`, con todas sus cifras. Queda un 19 % por encima del energético.
- **La rama energética del modelo queda contrastada en un punto**, con un 0.8 % de diferencia en la energía liberada, por encima de Abaqus. Sólo con el segundo factor de ancho la diferencia era del 0.3 %, por debajo. Este punto no decide entre las dos correcciones: en $L=3.5$ la distancia entre las dos puntas, con el taladro en medio, es el 45 % del ancho, cerca de la condición del ajuste del que sale la corrección, y la conversión a control en desplazamiento es aproximada. Lo que apoya los dos factores es la tabla VII de Newman y la comparación a igual longitud del apartado siguiente.
- **Hay ya una referencia de Abaqus para la energía**: $RE(3.5)=0.1305$. `ALLSE` es una salida de historia y Abaqus la guarda en precisión simple, con unas siete cifras.
- **Esa referencia es condicionada.** El ejemplo usa elementos de integración reducida. La energía de la rigidez artificial que Abaqus les añade no está en `ALLSE` sino en `ALLAE`, y no se ha leído cuánto cambia entre los dos análisis. Mientras no se lea, la diferencia medida no es una validación exacta ([07](../07-validacion-y-pruebas.md), apartado 7.1).

### Comparación a igual longitud con el ejemplo 2

| Punto de Abaqus | Factor de Abaqus | $t_{SC}$ del modelo | $t_{EC}$ del modelo | $t_{CC}$ del modelo | Diferencia de $t_{CC}$ | Rama que manda en el modelo |
|---|---|---|---|---|---|---|
| $L=2.0303$ | 3.7411 | 3.7554 | 3.7478 | 3.7554 | +0.38 % | Tensión, por un 0.2 % |
| $L=2.1788$ | 3.7688 | 3.7839 | 3.6865 | 3.7839 | +0.40 % | Tensión |
| $L=3.5$ | 3.9020 | 3.9157 | 3.2628 | 3.9157 | +0.35 % | Tensión |

**Lo que es seguro**, porque no depende del modelo:

1. El mínimo de Abaqus no supera el valor observado, 3.74112289746…: ese valor se alcanzó.
2. La ejecución del 4 de diciembre devolvió un valor un 0.738 % mayor. Quedó, por tanto, al menos esa cantidad por encima del mínimo.
3. Las dos longitudes devueltas difieren un 7 %. No es el error respecto de $l_c$, que no se conoce.
4. En $L=2.03$ el factor energético de Abaqus no supera ese mismo valor, porque el acoplado es el mayor de los dos. Esta cota no depende de qué rama mande. El del modelo vale 3.7478: queda al menos un 0.178 % por encima.
5. En $L=3.5$ manda la tensión.

Pasar del punto 4 a una diferencia de energía exige dos datos que no se conservan: que la energía liberada de Abaqus fuera positiva, porque el código toma su valor absoluto, y que la energía disipada fuera $G_c\,L$. Con los dos, la energía liberada del modelo sería en $L=2.03$ al menos un 0.35 % menor que la de Abaqus. Sólo con el segundo factor de ancho eran al menos un 0.75 % en el factor y un 1.5 % en la energía. Las cuatro cifras están redondeadas hacia abajo, porque son cotas inferiores; el script las da con más decimales.

**Lo que se infiere**, a partir de tres puntos y del modelo:

1. Los tres valores de Abaqus siguen la curva $t_{SC}$ del modelo con un desfase casi constante: +0.38 %, +0.40 % y +0.35 %. La pendiente entre las dos ejecuciones del ejemplo 2 es +0.186 por unidad de longitud; la de $t_{SC}$ del modelo en ese tramo, +0.192. La explicación más sencilla es que en los tres puntos manda la tensión. Con la corrección de dos factores el modelo dice lo mismo: en $L=2.03$ su rama tensional supera a la energética por un 0.2 %.
2. Si es así, el cruce de Abaqus está en $L\lesssim2.03$. El del modelo está en 2.02.
3. La energía del modelo queda un 0.8 % por encima de la de Abaqus en $L=3.5$ y, con las salvedades anteriores, al menos un 0.35 % por debajo en $L=2.03$. Una longitud efectiva de la grieta XFEM algo mayor que la nominal subiría la energía de Abaqus en los dos puntos, de modo que no explica las dos diferencias a la vez. Lo que cambia entre ellos es el propio modelo, que es menos fiable con la grieta larga.

Las tres son hipótesis. De las ejecuciones del ejemplo 2 sólo se conserva el factor acoplado, no sus dos componentes.

El optimizador actual, con los mismos datos, da resultados distintos y ninguno está contrastado como mínimo. El mejor punto de su rejilla de 100 candidatos para este modelo es $l=2.0303$, que es justo el que devolvió la ejecución del 21 de noviembre. Medir dónde está realmente el cruce, y con qué componentes, es la tarea F1-T1.

![Curvas del criterio acoplado](../figuras/cc-curvas-placa-taladro.png)

### Naturaleza del óptimo

Todo este apartado describe el modelo, no Abaqus.

| Magnitud | Valor |
|---|---|
| Longitud característica $E\,G_c/\sigma_c^2$ | 5.714 |
| $t_{SC}(l\to0)$ (tensión máxima en el borde del taladro) | 1.342 |
| Pendiente de $t_{SC}$ en el óptimo | +0.211 por unidad de longitud |
| Pendiente de $t_{EC}$ en el óptimo | −0.428 por unidad de longitud |
| $t_c^2\,G_{inc}(l_c)/G_c$ | 1.000 |
| $t_c^2\,G(l_c)/G_c$ | 1.461 |

- El mínimo está en el **cruce** de las dos curvas, con pendientes de signo opuesto: es un pico, no un mínimo suave. El script comprueba además, sobre una rejilla fina del intervalo de búsqueda, que ningún otro punto queda por debajo.
- La carga predicha por el criterio acoplado es 2.8 veces la que daría el criterio de tensión máxima por sí solo. El taladro es pequeño frente a la longitud característica y la predicción se aleja mucho de la de tensión máxima.
- Tras el salto, la tasa diferencial supera a la tenacidad en un 46 %. La punta tiene energía para seguir avanzando sin aumentar la carga. El valor 1.461 coincide con $1-2\,l_c\,t_{EC}'(l_c)/t_{EC}(l_c)$, que combina la derivada logarítmica de $t_{EC}$ con $t_c^2\,G_{inc}(l_c)=G_c$ en el cruce. [Fase 1, §5.1](../03-fase1-optimizacion.md#51-qué-ofrece-la-física) · [Fase 3, §4.1](../05-fase3-crecimiento-de-grieta.md#41-qué-pasa-justo-después-del-salto).
- El modelo no encuentra parada hasta $l=8.9$, de un ligamento de 9. El último tramo no se evalúa, y la corrección de ancho no es fiable tan cerca del borde.
- Una grieta de longitud $l_c$ ya presente empezaría a crecer, según Griffith, a una carga de $t_c/\sqrt{1.461}=3.105$.

![Tasa de liberación de energía](../figuras/g-incremental-vs-diferencial.png)

### Convergencia de métodos escalares

Intervalo de búsqueda $[0.1, 5.0]$ (el del ejemplo 2). Cada evaluación equivale a un análisis con grieta; $t_{SC}$ no cuesta nada. La función resuelta por los métodos de raíz es $h(l)=\ln t_{SC}(l)-\ln t_{EC}(l)$.

En este problema las cuatro rutinas terminan con un intervalo de 0.01 o menos. Illinois y Brent paran también si dan con una raíz exacta, aunque el intervalo siga abierto; aquí no ocurre. Los métodos de raíz evalúan además los dos extremos del intervalo inicial, que entran en la cuenta; la sección áurea sólo evalúa puntos interiores. El error es el del mejor punto evaluado, que no siempre es la coordenada que devuelve la rutina.

| Método | Evaluaciones | Error relativo en $t_c$ | Error en $l_c$ |
|---|---|---|---|
| Bisección sobre $h$ | 11 | $2.9\cdot10^{-4}$ | $5.2\cdot10^{-3}$ |
| Illinois sobre $h$ | 10 | $1.6\cdot10^{-5}$ | $2.8\cdot10^{-4}$ |
| **Brent (raíz) sobre $h$** | **7** | $1.2\cdot10^{-4}$ | $2.2\cdot10^{-3}$ |
| Sección áurea sobre $t_{CC}$ | 15 | $1.3\cdot10^{-4}$ | $1.1\cdot10^{-3}$ |
| Mejor punto posible de la rejilla fija de 100 candidatos, $l=2.0303$ | — | $6.7\cdot10^{-4}$ | $1.2\cdot10^{-2}$ |

![Convergencia de métodos escalares](../figuras/convergencia-metodos-escalares.png)

Lo que se puede y no se puede concluir:

- Resolver el cruce con Brent alcanza en 7 evaluaciones una precisión muy superior a la resolución de la malla. La optimización actual usa 15.
- La rejilla fija de la optimización actual limita poco la precisión en la carga: un 0.07 % en el mejor caso. Ese límite vale para las diez iteraciones que eligen sobre la rejilla, no para los cinco puntos iniciales, que son aleatorios y pueden caer en cualquier longitud. La ventaja de un método de cruce en este problema es el **número de análisis, el determinismo y el criterio de parada**, no una gran mejora de precisión.
- Estos números son del modelo suave. Con el ruido real de elementos finitos la tolerancia útil estará ligada al tamaño de elemento; eso se mide en la tarea F1-T1.

### Escalonado sintético

Si la punta de la grieta XFEM queda siempre en un borde de elemento, la longitud efectiva $l_{ef}$ está cuantizada y $t_{EC}$ deja de ser suave. Hay dos formas de modelarlo, y no son equivalentes:

| Modelo | Expresión | Qué representa | Forma |
|---|---|---|---|
| **Diente de sierra** | $\sqrt{G_c\,l/RE(l_{ef})}$ | El código actual: `evaluate_DE` mide la longitud sobre el camino nominal y la energía liberada sale de los elementos realmente cortados | Sube dentro de cada escalón y cae al pasar al siguiente |
| **Escalera** | $\sqrt{G_c\,l_{ef}/RE(l_{ef})}$ | Un código que usara la longitud efectiva también en la energía disipada | Constante dentro de cada escalón |

![Escalonado sintético](../figuras/escalonado-sintetico.png)

La figura redondea la longitud al múltiplo superior de un paso $d=0.05$. Con el diente de sierra:

- En la ventana dibujada, la curva se separa de la suave hasta un 2.06 %, y el mayor salto entre dos dientes es del 2.14 % de $t_c$. Son los límites laterales en los bordes de diente, no el mayor valor de los puntos dibujados.
- Junto al cruce hay dos magnitudes distintas. Dentro de un diente, $t_{EC}$ sube $\tfrac12\ln(1+d/l)$: un 1.2 %. Y al principio de cada diente queda por debajo de la curva suave en torno a $\frac{G}{G_{inc}}\frac{d}{2l}$: un 1.8 %, porque ahí la energía liberada es la de una grieta $d$ más larga que la que se paga. Esa separación vale $\tfrac12\ln[RE(l_{ef})/RE(l)]$ y crece hacia las grietas cortas: con este paso llega a 0.35 en $l=0.1$. En este modelo no supera $\ln(1+d/l)$ en ningún punto del intervalo.
- **El valor más bajo queda sesgado hacia abajo, y no se alcanza.** Dentro de cada diente las dos ramas crecen, así que el valor más bajo es el límite por la derecha del borde del diente: es un ínfimo, no un mínimo. Vale 3.7338 con $d=0.05$ y 3.7395 con $d=0.04$: un 0.5 % y un 0.4 % menos que los 3.7529 del modelo suave. Con la escalera queda en 3.7490, un 0.1 % menos; ahí también es un límite por la derecha, aunque con otro paso la escalera puede alcanzar su valor más bajo en un escalón entero donde mande la energía. Un optimizador que resolviera el diente de sierra hasta el final devolvería una carga algo menor que la del modelo continuo, y eso es un artefacto, no física.
- Hay una propiedad exacta: si la energía liberada no decrece con la longitud y la longitud efectiva no es menor que la nominal, el diente de sierra queda en todo punto por debajo de la curva suave, o igual.

Dos indicios de que el escalonado es real, y del tipo «hacia arriba»:

- La teoría de Abaqus dice que una grieta XFEM que puede propagarse atraviesa siempre elementos completos, sin funciones de punta ([documentación de XFEM](../10-referencias.md#abaqusxfem)). Lo dice de la grieta que avanza; no describe qué hace con una punta inicial dibujada dentro de un elemento.
- En un modelo mínimo con malla de lado 1 y la punta de la grieta en mitad de un elemento, Abaqus marca ese elemento como totalmente agrietado ([Anexo B](B-comprobaciones-7-diciembre.md)). Es un indicador de estado, no una medida de la energía ni de la apertura. Se ensayó una sola posición de la punta, y con otra malla.

Sigue siendo una **hipótesis**. La comprueba la tarea F1-T1 de la [Fase 1](../03-fase1-optimizacion.md), que además debe decir cuál de los dos modelos describe a Abaqus, o si no lo hace ninguno. En la malla real los escalones no serían regulares: ver el apartado A.8.

## A.5 Limitaciones

- **La rama energética está contrastada en un solo punto**, $L=3.5$, con un 0.8 % de diferencia y con la salvedad de la energía artificial. En $L=2.03$ sólo hay una cota sobre el factor energético, y traducirla a energía exige datos que no se conservan. La longitud de salto, el cociente de 1.46 tras el salto y la posición del cruce dependen de esa rama.
- La tabla I de Newman es para placa infinita. Entre sus puntos se interpola, y más allá de $a/R=3$ se extrapola.
- La corrección de ancho finito es una fórmula de ingeniería. Frente a la tabla VII de Newman queda a menos del 1 % con $2R/W=0.25$ mientras $2a/W\lt0.5$, y se separa más allá. No hay tabla para $2R/W=0.1$, que es el caso de esta placa. Esa condición equivale aquí a $a\lt4$; viene del ajuste tridimensional de 1984 y sólo sirve de referencia.
- La solución de Kirsch es de placa infinita. El reescalado da un factor de concentración de 3.015 en el borde del taladro. La fórmula de Heywood para una placa de ancho finito, $K_{tg}=\dfrac{2+(1-2R/W)^3}{1-2R/W}$, da 3.03 para este ancho. El informe de fuentes comprobó la fórmula en la segunda edición, ecuaciones 4.9 y 4.10. La ecuación y el intervalo del ajuste atribuido a Howland quedan por cotejar en la tercera edición. [Pilkey (1997)](../10-referencias.md#pilkey1997).
- La conversión a control en desplazamiento es exacta sólo para un modelo de un grado de libertad de carga. La placa de Abaqus tiene mordazas con desplazamiento uniforme.
- No se ha encontrado parada dentro del tramo evaluado. Esa conclusión depende de la corrección de ancho, que no es fiable cerca del borde libre.
- El modelo supone dos grietas simétricas, igual que la media placa de Abaqus.

## A.6 Cómo ejecutarlo

```text
python planning/anexos/benchmark_semianalitico.py
python planning/anexos/prototipo_crossing.py
python planning/anexos/prueba_crossing.py
python planning/anexos/malla_ejemplo.py
```

Los tres primeros necesitan Python 3 con `numpy` y `matplotlib`: el segundo carga el primero y el tercero carga el segundo. El cuarto sólo necesita `numpy`. No usan Abaqus ni importan código de `src/`. El primero imprime las tablas de los apartados A.3 y A.4 y regenera las cuatro figuras en `planning/figuras/`. El segundo imprime la tabla del apartado A.7 y comprueba cada una de sus filas. El tercero hace las dos pruebas de esfuerzo del apartado A.7 y tarda alrededor de un minuto. El cuarto lee el archivo de entrada del ejemplo e imprime las tablas del apartado A.8.

Para usar el modelo como función de prueba de un optimizador basta instanciar `PlacaConTaladro()` y llamar a `t_sc(l)`, `t_ec(l)` y `t_cc(l)`. Con `PlacaConTaladro(correccion_ancho='secante')` se recupera la versión del 7 de diciembre y, añadiendo `factor='ajuste'`, la del 4. El modelo rechaza longitudes fuera del tramo tabulado, de 0 a 8.9. En $l=0$ devuelve los límites: factor energético infinito y tasa incremental nula.

## A.7 Comprobación del pseudocódigo de `'crossing'`

`anexos/prototipo_crossing.py` sigue el pseudocódigo del apartado 7.2 de la [Fase 1](../03-fase1-optimizacion.md) y lo ejercita sobre este modelo y sobre funciones sintéticas. No es la implementación de la librería: sirve para comprobar que el procedimiento termina, que lo que devuelve es coherente con lo que dice de ello y cuántos análisis gasta. Se reescribió en la segunda ronda de revisión del 8 de diciembre, después de que un revisor lo atacara con casos construidos para hacerlo fallar ([Anexo C](C-revisiones-8-diciembre.md)). El script imprime la tabla siguiente y comprueba cada fila.

`anexos/prueba_crossing.py` lo somete además a dos pruebas de esfuerzo. La primera son 6 000 casos aleatorios con solución conocida: en ninguno queda una brecha por debajo del error real del punto devuelto, ni la cota superior de ese punto por debajo de su valor real. La segunda son 13 200 combinaciones de funciones, presupuesto, barrido, margen y certificación con tolerancias de $10^{-8}$: todas terminan sin pasar de su presupuesto. El oráculo de la primera lo escribió ese mismo revisor.

Intervalo $[0.1, 5.0]$, salvo en los casos D, E, G, I, K y M y en parte de los J y N, que usan otros. Barrido inicial de 4 puntos, salvo donde el caso lo cambia. Tolerancia en longitud 0.01 y en carga $10^{-3}$, salvo donde se indica otra. Presupuesto de 30 análisis salvo en los casos H, N y P. Cada lanzamiento sería un análisis con grieta. El contador cuenta lanzamientos, también los que fallan.

| Caso | Escenario | Motivo de parada | Análisis | Longitud | Carga | Error relativo en la carga | Brecha en $[a, l_{fin}]$ | Brecha en $[a_0, l_{fin}]$ | Brecha global por celdas |
|---|---|---|---|---|---|---|---|---|---|
| A. Modelo semianalítico, tolerancia en carga 0.01 | Cruce | Tolerancia | 8 | 2.0162 | 3.75383 | $2.5\cdot10^{-4}$ | $3.7\cdot10^{-4}$ | $6.1\cdot10^{-2}$ | 0.58 |
| A. Modelo semianalítico, tolerancia en carga 0.001 | Cruce | Tolerancia | 8 | 2.0162 | 3.75383 | $2.5\cdot10^{-4}$ | $3.7\cdot10^{-4}$ | $6.1\cdot10^{-2}$ | 0.58 |
| A. Modelo semianalítico, tolerancia en carga 0.0001 | Cruce | Tolerancia | 9 | 2.0212 | 3.75350 | $1.6\cdot10^{-4}$ | $2.8\cdot10^{-4}$ | $6.1\cdot10^{-2}$ | 0.58 |
| B. Valle energético junto al cruce | Valle energético | Tolerancia | 18 | 0.9994 | 1.60000 | $7.0\cdot10^{-8}$ | 0 | 0.35 | — |
| C. Escalera de paso 0.05, margen 0 | Cruce | Tolerancia | 10 | 2.0044 | 3.74992 | $2.5\cdot10^{-4}$ | $8.1\cdot10^{-4}$ | $6.0\cdot10^{-2}$ | 0.58 |
| C. Escalera de paso 0.05, margen 0.01 | Cruce | Resolución insuficiente | 16 | 2.0572 | 3.76091 | $3.2\cdot10^{-3}$ | $6.4\cdot10^{-3}$ | $6.3\cdot10^{-2}$ | 0.58 |
| C. Escalera de paso 0.05, margen 0.02, parando en el primer punto incierto | Indeterminado | Resolución insuficiente | 7 | 2.0965 | 3.76868 | $5.3\cdot10^{-3}$ | $7.3\cdot10^{-2}$ | $7.3\cdot10^{-2}$ | 0.6 |
| C. Escalera de paso 0.05, margen 0.02 | Indeterminado | Resolución insuficiente | 17 | 2.1094 | 3.77115 | $5.9\cdot10^{-3}$ | $1.3\cdot10^{-2}$ | $6.7\cdot10^{-2}$ | 0.59 |
| C. Diente de sierra de paso 0.05, margen 0 | Cruce | Tolerancia | 12 | 1.9600 | 3.74017 | $1.7\cdot10^{-3}$ | $9.0\cdot10^{-4}$ | $5.8\cdot10^{-2}$ | 0.57 |
| C. Diente de sierra de paso 0.05, margen 0.01 | Indeterminado | Resolución insuficiente | 19 | 1.9560 | 3.73926 | $1.5\cdot10^{-3}$ | $5.3\cdot10^{-3}$ | $6.2\cdot10^{-2}$ | 0.58 |
| C. Diente de sierra de paso 0.05, margen 0.02, parando en el primer punto incierto | Indeterminado | Resolución insuficiente | 7 | 2.0295 | 3.75524 | $5.7\cdot10^{-3}$ | $7.3\cdot10^{-2}$ | $7.3\cdot10^{-2}$ | 0.6 |
| C. Diente de sierra de paso 0.05, margen 0.02 | Cruce | Resolución insuficiente | 20 | 2.1021 | 3.76976 | $9.6\cdot10^{-3}$ | $1.6\cdot10^{-2}$ | $6.6\cdot10^{-2}$ | 0.59 |
| C. Diente de sierra de paso 0.05, margen local ln(1 + d/l) | Cruce | Resolución insuficiente | 18 | 2.1021 | 3.76976 | $9.6\cdot10^{-3}$ | $1.9\cdot10^{-2}$ | $6.6\cdot10^{-2}$ | 0.63 |
| C. Escalera de paso 0.04, margen 0 | Cruce | Tolerancia | 10 | 2.0017 | 3.74935 | $9.9\cdot10^{-5}$ | $7.9\cdot10^{-4}$ | $6.0\cdot10^{-2}$ | 0.58 |
| C. Escalera de paso 0.04, margen 0.01 | Indeterminado | Resolución insuficiente | 16 | 2.0551 | 3.76048 | $3.1\cdot10^{-3}$ | $6.6\cdot10^{-3}$ | $6.4\cdot10^{-2}$ | 0.58 |
| C. Escalera de paso 0.04, margen 0.02, parando en el primer punto incierto | Cruce | Resolución insuficiente | 8 | 2.1221 | 3.77356 | $6.6\cdot10^{-3}$ | $6.7\cdot10^{-2}$ | $6.7\cdot10^{-2}$ | 0.59 |
| C. Escalera de paso 0.04, margen 0.02 | Cruce | Resolución insuficiente | 16 | 2.1221 | 3.77356 | $6.6\cdot10^{-3}$ | $1.4\cdot10^{-2}$ | $6.7\cdot10^{-2}$ | 0.59 |
| C. Diente de sierra de paso 0.04, margen 0 | Cruce | Tolerancia | 13 | 1.9663 | 3.74158 | $5.6\cdot10^{-4}$ | $1.0\cdot10^{-3}$ | $5.8\cdot10^{-2}$ | 0.57 |
| C. Diente de sierra de paso 0.04, margen 0.01 | Indeterminado | Resolución insuficiente | 17 | 2.0101 | 3.75115 | $3.1\cdot10^{-3}$ | $6.6\cdot10^{-3}$ | $6.1\cdot10^{-2}$ | 0.58 |
| C. Diente de sierra de paso 0.04, margen 0.02, parando en el primer punto incierto | Cruce | Resolución insuficiente | 10 | 2.1012 | 3.76958 | $8.0\cdot10^{-3}$ | $6.6\cdot10^{-2}$ | $6.6\cdot10^{-2}$ | 0.46 |
| C. Diente de sierra de paso 0.04, margen 0.02 | Indeterminado | Resolución insuficiente | 20 | 2.0405 | 3.75750 | $4.8\cdot10^{-3}$ | $1.2\cdot10^{-2}$ | $6.5\cdot10^{-2}$ | 0.59 |
| C. Diente de sierra de paso 0.04, margen local ln(1 + d/l) | Indeterminado | Resolución insuficiente | 18 | 2.0405 | 3.75750 | $4.8\cdot10^{-3}$ | $1.5\cdot10^{-2}$ | $6.4\cdot10^{-2}$ | 0.59 |
| D. Tres cruces, intervalo [1.5, 4.5] | Cruce | Tolerancia | 11 | 1.9998 | 1.40047 | $3.3\cdot10^{-4}$ | $3.7\cdot10^{-4}$ | $7.7\cdot10^{-2}$ | — |
| D. Tres cruces, intervalo [1.2, 4.3] | Cruce | Tolerancia | 7 | 3.9995 | 1.80140 | 0.29 | $8.3\cdot10^{-4}$ | 0.45 | — |
| E. Tensión en el extremo inferior | Extremo inferior | Tolerancia | 1 | 0.5000 | 2.05000 | — | — | — | 0 |
| F. Sin cruce | Sin cruce | Tolerancia | 17 | 2.0002 | 1.00000 | $2.7\cdot10^{-8}$ | — | — | — |
| F. Dos cruces entre puntos del barrido | Cruce | Tolerancia | 10 | 2.0006 | 1.40013 | $9.2\cdot10^{-5}$ | $7.1\cdot10^{-4}$ | 0.1 | — |
| G. Perfil de $t_{SC}$ decreciente | — | No aplicable | 0 | — | — | — | — | — | — |
| G. $t_{SC}$ infinito al principio y finito después | — | No aplicable | 0 | — | — | — | — | — | — |
| G. $t_{SC}$ que baja muy despacio | — | No aplicable | 0 | — | — | — | — | — | — |
| H. Presupuesto de 2: se agota en el barrido | Indeterminado | Presupuesto agotado en el barrido | 2 | 0.3684 | 5.37042 | — | — | — | 1.3 |
| H. Presupuesto de 6: se agota al refinar el cruce | Indeterminado | Presupuesto agotado en el cruce | 6 | 2.1297 | 3.77497 | $5.9\cdot10^{-3}$ | $6.7\cdot10^{-2}$ | $6.7\cdot10^{-2}$ | 0.59 |
| H. Un análisis menos de los necesarios: se agota en la sonda de pendiente | Cruce | Presupuesto agotado en la sonda de pendiente | 7 | 2.0162 | 3.75383 | $2.5\cdot10^{-4}$ | $3.7\cdot10^{-4}$ | $6.1\cdot10^{-2}$ | 0.58 |
| H. Caso B con dos análisis menos: se agota al minimizar el valle | Indeterminado | Presupuesto agotado en un valle | 16 | 1.0034 | 1.60000 | $2.1\cdot10^{-6}$ | 0 | 0.35 | — |
| H. Certificación pedida con un análisis de margen: se agota al certificar | Cruce | Presupuesto agotado en la certificación | 9 | 2.0162 | 3.75383 | $2.5\cdot10^{-4}$ | $3.7\cdot10^{-4}$ | $6.1\cdot10^{-2}$ | 0.34 |
| I. Raíz exacta con redondeo desfavorable | Cruce | Tolerancia | 5 | 2.0000 | 1.40000 | 0 | $1.4\cdot10^{-3}$ | 0.17 | — |
| I. Raíz exacta en el extremo superior | Cruce | Tolerancia | 4 | 2.0000 | 2.00000 | 0 | $5.0\cdot10^{-3}$ | 1 | — |
| K. El mejor punto queda a la izquierda del tramo inicial | Valle energético | Tolerancia | 12 | 1.0000 | 1.10000 | 0 | 0 | 0 | — |
| L. Se busca un valle y gana el cruce | Cruce | Tolerancia | 19 | 2.2050 | 2.10248 | $1.2\cdot10^{-3}$ | $1.6\cdot10^{-3}$ | 0.25 | — |
| M. Factor energético infinito en todo el intervalo | — | Sin candidato finito | 4 | — | — | — | — | — | — |
| M. Factor energético infinito a la izquierda | Cruce | Tolerancia | 7 | 2.4159 | 1.24178 | $1.3\cdot10^{-4}$ | $1.5\cdot10^{-4}$ | 0.18 | — |
| J. Entrada no válida: $l_{min}=0$ | — | Rechazado con un error claro | 0 | — | — | — | — | — | — |
| J. Entrada no válida: tolerancia en longitud por debajo de la resolución | — | Rechazado con un error claro | 0 | — | — | — | — | — | — |
| J. Entrada no válida: presupuesto que no es un entero | — | Rechazado con un error claro | 0 | — | — | — | — | — | — |
| J. Entrada no válida: barrido que no es un entero | — | Rechazado con un error claro | 0 | — | — | — | — | — | — |
| J. Entrada no válida: margen de ruido mayor que 1 | — | Rechazado con un error claro | 0 | — | — | — | — | — | — |
| J. Entrada no válida: $t_{SC}$ negativo | — | Rechazado con un error claro | 0 | — | — | — | — | — | — |
| J. Entrada no válida: $t_{EC}$ negativo | — | Rechazado con un error claro | 1 | — | — | — | — | — | — |
| J. $t_{SC}$ infinito a partir de $l=3$: intervalo recortado | Cruce | Tolerancia | 8 | 2.0204 | 3.75333 | $1.1\cdot10^{-4}$ | $2.8\cdot10^{-4}$ | 0.15 | 0.51 |
| J. $t_{SC}$ infinito en todo el intervalo | — | Camino no admisible en tensión | 0 | — | — | — | — | — | — |
| J. El mínimo está en la última franja admisible | Cruce | Tolerancia | 4 | 1.9990 | 1.00000 | 0 | 0 | 0 | 0 |
| J. Zona admisible de un solo punto | Sin cruce | Tolerancia | 1 | 1.0000 | 2.00000 | 0 | — | — | 0 |
| J. Extremo que no coincide con su clave de caché | Extremo inferior | Tolerancia | 1 | 1.0000 | 1.00000 | 0 | — | — | 0 |
| N. Ruido: el menor valor observado no es el punto devuelto | Indeterminado | Resolución insuficiente | 2 | 2.0000 | 1.00100 | $5.0\cdot10^{-4}$ | — | — | $1.0\cdot10^{-3}$ |
| N. Ruido: RE incompatible entre puntos no vecinos | Sin cruce | Resolución insuficiente | 8 | 1.0000 | 1.00000 | — | — | — | — |
| N. Ruido: gana un punto de signo incierto | Indeterminado | Resolución insuficiente | 29 | 3.0000 | 3.00000 | — | 0 | 2.1 | — |
| N. Ruido: valle que no se puede refinar | Sin cruce | Resolución insuficiente | 5 | 3.0000 | 0.98586 | $1.4\cdot10^{-2}$ | — | — | 0.24 |
| N. Dos valles anchos a la izquierda del cruce | Valle energético | Tolerancia | 51 | 1.5694 | 1.20010 | $8.0\cdot10^{-5}$ | 0 | 0 | — |
| N. Valle con hombros planos | Sin cruce | Tolerancia | 23 | 2.0001 | 1.00011 | $1.1\cdot10^{-4}$ | — | — | — |
| N. Franja de tensión entre dos puntos del barrido, sin certificar | Sin cruce | Tolerancia | 2 | 1.0000 | 1.20000 | 0.2 | — | — | 0.2 |
| N. La misma, con certificación | Cruce | Tolerancia | 11 | 1.1351 | 1.00000 | 0 | 0 | 0 | 0 |
| N. Los dos factores multiplicados por $10^{200}$ | Cruce | Tolerancia | 5 | 3.2786 | $1.66\cdot10^{200}$ | — | $6.7\cdot10^{-4}$ | 0.38 | 0.38 |
| N. Factores que difieren en $10^{-14}$ | Cruce | Tolerancia | 2 | 2.0000 | $1.00\cdot10^{100}$ | — | 0 | 0 | 0 |
| N. Escalera sobre malla irregular, con su energía disipada | Sin cruce | Tolerancia | 28 | 0.9000 | 0.89443 | 0 | — | — | $7.4\cdot10^{-2}$ |
| P. Modelo semianalítico con refinamiento de celdas, tolerancia 0.01 | Cruce | Tolerancia | 19 | 2.0162 | 3.75383 | $2.5\cdot10^{-4}$ | $3.7\cdot10^{-4}$ | $6.1\cdot10^{-2}$ | $9.9\cdot10^{-3}$ |
| P. Modelo semianalítico con refinamiento de celdas, tolerancia 0.001 | Cruce | Tolerancia | 27 | 2.0162 | 3.75383 | $2.5\cdot10^{-4}$ | $3.7\cdot10^{-4}$ | $6.1\cdot10^{-2}$ | $8.7\cdot10^{-4}$ |
| P. Diente de sierra de paso 0.05 con refinamiento de celdas, tolerancia 0.01 | Cruce | Tolerancia | 29 | 1.9650 | 3.74129 | $2.0\cdot10^{-3}$ | $1.2\cdot10^{-3}$ | $5.8\cdot10^{-2}$ | $7.6\cdot10^{-3}$ |
| P. Mínimo interior suave con refinamiento de celdas, tolerancia 0.01 | Sin cruce | Tolerancia | 46 | 1.0006 | 0.70711 | $8.0\cdot10^{-8}$ | — | — | $9.6\cdot10^{-3}$ |

Qué significa cada columna:

- **Escenario.** Lo que indica el punto devuelto. «Cruce»: es un extremo del cruce. «Valle energético»: es un punto a la izquierda del cruce donde manda la energía. «Sin cruce»: no se ha evaluado ningún punto donde mande la tensión. «Extremo inferior»: la tensión manda ya en el extremo corto del intervalo. «Indeterminado»: la búsqueda no terminó, el punto devuelto es incierto, no hay $a$, o no hay $b$ y algún punto evaluado es incierto.
- **Motivo de parada.** Por qué se detuvo. Si se agota el presupuesto, dice en qué fase. Sólo el agotamiento en el barrido, en el cruce o en un valle pide el respaldo.
- **Error relativo en la carga.** Frente al valor conocido de cada caso. En los casos C es el ínfimo de la función escalonada.
- **Las tres brechas** valen $\max(0,(U-L)/L)$. $U$ es siempre la cota superior del punto devuelto: su valor, o su valor con el margen de ruido. $L$ es una cota inferior del criterio en un tramo. Una brecha de 0.58 dice que el mínimo de ese tramo puede quedar hasta un 37 % por debajo del valor devuelto, $0.58/1.58$.
- **Brecha en $[a, l_{fin}]$.** $L=t_{SC}(a)$, con $a$ el último punto del cruce donde manda la energía. El refinamiento del cruce se detiene con ella, aplicada a sus dos extremos.
- **Brecha en $[a_0, l_{fin}]$.** Lo mismo desde $a_0$, el punto donde manda la energía con el que empezó el refinamiento. Cubre otros cruces que pueda haber entre $a_0$ y $a$. $a_0$ suele ser un punto del barrido; si el cruce apareció al refinar un valle, es un punto de esa búsqueda.
- **Brecha global por celdas.** Todo el intervalo. Necesita que la energía liberada y la disipada no decrezcan con la longitud (apartado 7 de la Fase 1), y sólo se calcula en los casos que lo declaran: los del modelo de la placa, el último P y algunos N. Las demás funciones son inventadas y no tienen por qué cumplirlo. Un guion indica que no se declaró la hipótesis o que los puntos evaluados la contradicen. En el escenario «extremo inferior» vale cero sin hipótesis alguna.
- **$l_{fin}$** es el final de la zona donde $t_{SC}$ es finito. Coincide con el extremo largo del intervalo salvo en los casos J que lo recortan.

Qué enseñó el prototipo, con las dos reescrituras del 8 de diciembre:

1. **Hace falta comprobar la pendiente a la izquierda del cruce.** En la primera versión, el caso B devolvía el cruce y no el valle: el valle estaba pegado al cruce y caía entre dos puntos del barrido. Ahora se asegura un punto evaluado a la izquierda de $a$, a una distancia entre la tolerancia en longitud y el 5 % de $a$: en el caso A queda a 0.10 y cuesta un análisis. Esa sonda sólo añade un punto. Si hay valle lo dicen los valores evaluados. No es infalible: un mínimo más estrecho que la separación entre puntos sigue sin verse.
2. **La brecha funciona como criterio de parada.** En el caso A el error real, $2.5\cdot10^{-4}$, queda por debajo de la brecha, $3.7\cdot10^{-4}$.
3. **Hay que cerrar el intervalo cuando la raíz se alcanza por un solo lado, y salir.** En el caso D con $[1.5, 4.5]$, el método de Brent da exactamente con el cruce central. Evaluar un punto a su izquierda muestra que ahí manda la tensión, luego ese cruce no era el primero, y el refinamiento sigue. Si en ese punto manda la energía, el intervalo está cerrado y hay que salir sin volver a comparar su ancho con la tolerancia: por redondeo, $b-(b-0.01)$ puede salir mayor que 0.01, y el paso se repetiría sin fin. Es el primer caso I.
4. **Todo paso debe estrechar el intervalo.** Antes de evaluar un punto se comprueba que se distingue de los dos extremos. Si no, se sale con el motivo «límite numérico». Una tolerancia en longitud menor que la resolución de la máquina se rechaza como entrada no válida.
5. **Un punto donde manda la tensión hace innecesario todo lo que queda a su derecha.** Como $t_{SC}$ no decrece, a la derecha de ese punto el criterio no puede valer menos que en él. De ahí sale una sola regla para varios cruces: $b$ es siempre el punto evaluado más corto donde manda la tensión, y si aparece otro más corto, al refinar un valle o al certificar, se vuelve a refinar el cruce. En el segundo caso F las dos curvas se cruzan dos veces entre puntos del barrido, y se llega a 1.4001 en 10 análisis.
6. **La hipótesis de cruce único importa, y no se detecta sola.** En el caso D con $[1.2, 4.3]$ se devuelve el tercer cruce, con un error del 29 %. La brecha desde $a$ es pequeña, pero sólo habla del tramo a su derecha. La brecha desde $a_0$, 0.45, sí cubre el error. Reducirla exige más puntos en el barrido inicial.
7. **El punto devuelto y las brechas tienen que hablar del mismo punto.** Con margen de ruido, el punto de menor valor observado puede valer en realidad más que otro. Se devuelve el de menor cota superior, y las tres brechas usan esa cota. El de menor valor observado se anota aparte. En el primer caso N el menor valor observado, 1.000, podría ser 1.10; se devuelve el otro punto, que vale 1.001 con seguridad. La versión anterior devolvía el primero con la brecha del segundo.
8. **A igualdad de valor hay una regla, y no depende del orden de evaluación.** Gana $b$, el punto más corto donde manda la tensión, si está entre los empatados; si no, la grieta más corta. En una meseta de $t_{SC}$ eso devuelve el extremo del cruce; en el caso K, donde empatan varios puntos de un valle plano, el más corto. El script comprueba en cada ejecución que el punto devuelto es el último que pasó a ser el mejor durante la búsqueda: así, quien guarde el ODB cada vez que una evaluación pasa a ser la mejor tiene al final el del punto devuelto.
9. **La longitud evaluada es la pedida.** La clave de la caché, redondeada a 12 cifras, sólo sirve para encontrar un registro. La versión anterior evaluaba en la clave: un extremo del intervalo podía moverse y caer al otro lado de un salto. Caso J «extremo que no coincide con su clave de caché».
10. **La zona admisible se recorta en su frontera.** Si $t_{SC}$ se hace infinito dentro del intervalo, la frontera se busca por bisección y no se toma el último nudo finito de una malla auxiliar: el mínimo puede estar en esa franja. La salida da el intervalo pedido y el efectivo. Casos J «el mínimo está en la última franja admisible» y «zona admisible de un solo punto».
11. **La aplicabilidad se comprueba antes de recortar, y sobre el máximo acumulado.** Un perfil que pasa de infinito a finito también decrece, y puede darse con el criterio promediado. Un descenso lento, que ningún par de puntos vecinos delata, se detecta comparando cada valor con el mayor de los anteriores. Los tres casos G van al respaldo sin gastar un análisis. Además, cada $t_{SC}$ nuevo debe caber entre sus vecinos conocidos. En el prototipo $t_{SC}$ es una función y esto es una comprobación por muestreo; en la librería el perfil sale de una sola lectura y no decrece por construcción.
12. **Los signos y las brechas no dependen de la escala.** Sin margen, quién manda se decide comparando los dos factores, no sus logaritmos. Las brechas y las medias se calculan con logaritmos, sin productos intermedios. Multiplicar los dos factores por $10^{200}$ no cambia los puntos evaluados ni el resultado: dos casos N.
13. **El presupuesto cuenta lanzamientos.** Tiene que ser un entero, igual que el número de puntos del barrido. Un análisis que falla también lo gasta. La caché evita lanzamientos; su tamaño no es el contador.
14. **Quedarse sin presupuesto no siempre es un fallo, y la salida dice en qué fase ocurrió.** Los cinco casos H lo agotan en el barrido, al refinar el cruce, en la sonda de pendiente, al minimizar un valle y al certificar. En el primero, el segundo y el cuarto la búsqueda queda incompleta y se pide el respaldo. En el tercero el cruce ya estaba cerrado: el punto vale y queda anotado que falta comprobar el valle. En el quinto el punto vale y falta cerrar la brecha global.
15. **La salida tiene las mismas claves en todos los casos.** Escenario, motivo de parada, fase, si se alcanzó la tolerancia, si procede el respaldo, qué quedó pendiente, el punto devuelto con su cota superior y su clase, el cruce, las tres brechas y los contadores. La versión anterior mezclaba todo en un solo «estado» y algunas salidas no decían en qué fase se había parado.
16. **Un valle se refina desde una terna que conserva el mejor punto, y se refinan todos los mínimos del barrido que pueden ganar.** La versión anterior refinaba sólo el mejor punto del barrido con una sección áurea de dos sondas: con dos valles anchos devolvía el menos profundo, con un error del 17 %, y con hombros planos podía descartar la mitad que contenía el fondo. Ahora cada mínimo local entre los puntos evaluados se refina desde la terna formada por él y sus dos vecinos, y una meseta se refina una sola vez. Casos N «dos valles anchos» y «valle con hombros planos».
17. **Lo que queda entre dos puntos del barrido no se ve sin la cota por celdas.** En el caso N «franja de tensión», el mínimo está en una franja estrecha que cae entre los dos puntos del barrido. Sin certificar se devuelve 1.2 y la brecha global avisa de que el mínimo puede estar un 20 % más abajo. Con certificación, una de las celdas refinadas da con la franja, se refina el cruce y se devuelve 1.0 en 11 análisis.
18. **La etiqueta es la del punto devuelto y se decide al final.** En el caso L hay un mínimo a la izquierda del cruce, se refina y queda por encima del cruce: el escenario es «cruce». Un punto de signo incierto puede ser el mejor: entonces el escenario es «indeterminado», no «valle energético». Si al certificar aparece un punto donde manda la tensión, el resultado deja de ser «sin cruce».
19. **Una energía infinita no es un candidato.** Si el factor energético es infinito en todos los puntos del barrido, el resultado no lleva longitud ni carga: primer caso M. Si lo es sólo en el extremo izquierdo, no hay valor que interpolar y se biseca hasta tener dos valores finitos: segundo caso M.
20. **La cota por celdas necesita la energía disipada de cada evaluación.** La forma $t_{EC}(v)\sqrt{u/v}$ sólo vale si la energía disipada es proporcional a la longitud. Con la escalera no lo es, y la versión anterior la usaba igual. Ahora cada evaluación puede dar su energía disipada, y la cota es $\max\{t_{SC}(u),\ \sqrt{DE(u)/RE(v)}\}$. La compatibilidad con la hipótesis se comprueba entre todos los pares de puntos, no sólo entre vecinos: en el segundo caso N los vecinos son compatibles y el primer punto con el último no, y la brecha no se da. Que los puntos sean compatibles no prueba la hipótesis.
21. **Sin margen, el procedimiento persigue los escalones.** Con energía en escalera converge al borde de un escalón en 10 análisis. Con diente de sierra y pasos de 0.03 a 0.07 gasta entre 12 y 30 y devuelve una carga entre un 0.30 % y un 0.74 % por debajo de la del modelo suave: es el artefacto. En uno de los cinco pasos agota el presupuesto de 30 minimizando un diente.
22. **Con margen, el cruce se localiza hasta donde el ruido deja.** Cuando aparece un punto de signo incierto, el método de Brent ya no sirve. Se han medido dos maneras de seguir, con un margen de 0.02 y los cinco pasos del diente de sierra. Parar ahí: de 7 a 10 análisis y una brecha en $[a, l_{fin}]$ del 6.6 al 7.8 %. Acercar $a$ y $b$ por bisección a los dos bordes de la banda de ruido: de 18 a 22 análisis y una brecha del 1.2 al 1.6 %. Con la escalera, 7 u 8 análisis y alrededor de un 7 %, frente a 16 o 17 y un 1.3 o 1.4 %. El prototipo hace lo segundo salvo que se le pida lo primero. La bisección empieza en los extremos del intervalo inicial; empezarla donde la pendiente de $h$ predice el borde de la banda ahorraría análisis, y no se ha prototipado.
23. **Un margen constante no acota el error en todo el intervalo.** El diente de sierra se separa de la curva suave $\tfrac12\ln[RE(l_{ef})/RE(l)]$, que crece hacia las grietas cortas: en torno a 0.02 junto al cruce y hasta 0.35 en $l=0.1$ con paso 0.05. Las filas con margen 0.02 son un ensayo de sensibilidad: sus brechas valen frente a la función escalonada con ese margen, no frente a la curva suave. Para acotar frente a la curva suave hace falta un margen que dependa de la longitud. En este modelo $RE(l)/l^2$ no crece, y entonces $\ln(1+d/l)$ acota el error en todo el intervalo; el script comprueba las dos cosas. Con ese margen el prototipo gasta de 16 a 25 análisis, la brecha en $[a, l_{fin}]$ queda entre el 1.1 y el 2.9 % y el punto devuelto no supera al óptimo suave en más de la brecha global.
24. **La brecha global por celdas es gratis de calcular y cara de cerrar.** Con los 8 análisis del caso A vale 0.58: el mínimo de todo el intervalo puede quedar hasta un 37 % por debajo del valor devuelto, porque la celda entre los puntos 0.37 y 1.36 del barrido es ancha. Evaluando cada vez el centro de la celda con la cota más baja, se llega al 1 % con 19 análisis y al 0.1 % con 27: 2.4 y 3.4 veces los 8 de la búsqueda sin certificar. Con diente de sierra y sin margen, 29 análisis para el 1 %. En un mínimo interior suave cuesta más: 46 análisis para el 1 %, 17 de ellos para encontrarlo.
25. **El coste de un valle depende del método.** El prototipo usa sección áurea, por simplicidad, y gasta 18 análisis en el caso B y 17 en el primer F. El plan propone el método de Brent para mínimos, con la misma terna de partida, que debería necesitar menos. No se ha prototipado.
26. **Las entradas se comprueban antes de empezar.** Un extremo inferior nulo, un presupuesto que no es un entero o un margen mayor que 1 se rechazan. Un factor tensional negativo no es un caso que optimizar: es el defecto del criterio tensional del código actual ([02b](../02b-fase0-correcciones.md)). Un factor energético negativo sólo se descubre al evaluarlo, y cuesta ese análisis.
27. **El mínimo de tensión se toma después de interpolar.** Con un perfil de tensiones 1, 3 y 0.5 en tres nudos, el mínimo hasta la mitad del segundo tramo es 1. Interpolar entre los mínimos acumulados de los nudos daría 0.75, que no es el mínimo de ningún perfil.

Los casos B a N son funciones inventadas para provocar cada rama. No dicen nada sobre Abaqus.

## A.8 La malla junto a la línea de la grieta

Medida sobre el archivo de entrada con `anexos/malla_ejemplo.py`. La malla no es uniforme y **sólo tiene un nodo sobre $y=0$**: el del borde del taladro, $(1,0)$. La grieta candidata corta los elementos por dentro.

Tamaño global: raíz del área media 0.049, mediana 0.048; el 90 % de los elementos está entre 0.031 y 0.065, y el mayor mide 0.125.

Junto a la línea de la grieta, en la banda $\lvert y\rvert\lt0.025$:

| Tramo de $x$ | Longitud de grieta | Raíz del área, mediana | Cuerda de $y=0$ en cada elemento, mediana y rango | Arista casi horizontal, mediana |
|---|---|---|---|---|
| 1.0 a 1.5 | 0 a 0.5 | 0.025 | 0.023; de 0.003 a 0.033 | 0.026 |
| 1.5 a 2.0 | 0.5 a 1.0 | 0.035 | 0.026; de 0.002 a 0.051 | 0.032 |
| 2.0 a 3.0 | 1.0 a 2.0 | 0.045 | 0.043; de 0.003 a 0.061 | 0.047 |
| 3.0 a 6.0 | 2.0 a 5.0 | 0.048 | 0.041; de 0.001 a 0.073 | 0.050 |
| 6.0 a 10.0 | 5.0 a 9.0 | 0.041 | 0.036; de 0.001 a 0.068 | 0.039 |
| **3.0 a 3.2, la punta en el cruce** | 2.0 a 2.2 | 0.050 | 0.050; de 0.012 a 0.069 | 0.056 |

Cada columna responde a una pregunta:

- **Raíz del área.** Es un tamaño medio del elemento, sin dirección. El mayor elemento de esta banda estrecha mide 0.062.
- **Cuerda de $y=0$.** Es el tramo de la línea de la grieta dentro de cada elemento. La línea corta 264 elementos, con cuerdas de 0.001 a 0.073 y mediana 0.034. Si la longitud efectiva de la grieta XFEM cambia de elemento en elemento, los escalones no son regulares: miden lo que mida cada cuerda.
- **Arista casi horizontal.** Es la medida más parecida a un «tamaño de elemento» en la dirección de la grieta.

Consecuencias:

- Junto a la punta en el cruce el elemento mide unos 0.05. Es el orden de la resolución que cabe esperar en la longitud.
- El barrido fino de F1-T1 debe muestrear por debajo de la cuerda más corta que interese, no de un paso fijo.
- Para AT2 con $\ell=0.60$ el tamaño recomendado es de 0.12 a 0.30 ([06](../06-fase4-phase-field.md)). La malla lo cumple en toda la banda de daño, según las dos tablas siguientes.

La banda de daño de *phase field* es mucho más ancha que la línea de la grieta. Tamaño de los elementos del ligamento, $x\ge1$, con el centro a menos de una distancia dada de $y=0$:

| Distancia a $y=0$ | Elementos | Raíz del área, mediana | Percentil 95 | Mayor elemento | A qué corresponde |
|---|---|---|---|---|---|
| 0.025 | 276 | 0.042 | 0.055 | 0.062 | La línea de la grieta |
| 0.6 | 6 340 | 0.041 | 0.056 | 0.067 | Una longitud $\ell$ de AT2 |
| 1.8 | 17 742 | 0.043 | 0.056 | 0.077 | Banda de AT2 con $\ell=0.6$: daño mayor que 0.05 |
| 4.3 | 38 753 | 0.045 | 0.057 | 0.077 | Banda de AT1 con $\ell=2.14$: ancho $4\ell$ |

El mayor elemento de toda la malla, 0.125, queda fuera de esas franjas.

La raíz del área no tiene dirección. En *phase field* el daño varía sobre todo en la dirección normal a la grieta, que aquí es la vertical. La tabla siguiente mide el mayor tramo vertical contenido en cada elemento de la banda de AT2, $\lvert y\rvert\lt\ell\ln20$:

| Longitud interna $\ell$ | Semiancho de la banda | Elementos | Tramo vertical, mediana | Percentil 95 | Máximo | Elementos que pasan de $\ell/5$ |
|---|---|---|---|---|---|---|
| 0.40 | 1.198 | 12 155 | 0.047 | 0.066 | 0.097 | 36 |
| 0.50 | 1.498 | 14 988 | 0.047 | 0.066 | 0.097 | 0 |
| 0.60 | 1.797 | 17 724 | 0.047 | 0.066 | 0.097 | 0 |

El elemento con el mayor tramo vertical tiene el centro en $(4.36,\,-1.16)$ y una raíz del área de 0.065. Con cinco elementos por longitud interna, $\ell=0.4$ falla en 36 de los 12 155 elementos de su banda. La menor longitud que lo cumple en todos es 0.48: unos 0.5. Con la raíz del área, cuyo máximo en la banda es 0.077, 0.4 parecía alcanzable. Para una grieta con otra dirección hay que repetir la medida en la dirección normal a ella.
