# 01. FAQ y Resolucion de Problemas

Navegacion: [Portada Wiki](../index.md) > [05. FAQ y Desarrollo](01-resolucion-problemas-faq.md) > FAQ y Resolucion de Problemas

================================================================================
1. PREGUNTAS FRECUENTES Y DIAGNOSTICO DE INCIDENCIAS
================================================================================

1.1. Error por archivo bloqueado (.lck)
--------------------------------------------------------------------------------
Sintoma:
Abaqus se detiene indicando que la base de datos o el job no pueden abrirse porque el archivo `.lck` ya existe en el directorio de salida.

Causa:
Si una simulacion previa se interrumpe de forma abrupta (por ejemplo, cancelando con Ctrl+C o por un error de sintaxis previo al cierre), Abaqus deja un fichero testigo con extension `.lck` que bloquea el acceso concurrente al modelo.

Solución:
Compruebe primero que no haya ningún trabajo o sesión de Abaqus utilizando el ODB. Solo si el bloqueo ha quedado obsoleto tras una interrupción, cierre las sesiones correspondientes y retire el archivo `.lck` concreto antes de reintentar.

1.2. El multiplicador t_SC devuelve 'inf'
--------------------------------------------------------------------------------
Sintoma:
El criterio tensional, y por tanto el criterio acoplado, devuelve `inf`.

Causas fisicas y soluciones:
- `evaluate_stress_criterion` devuelve `inf` cuando `min(snn) <= 0`: al menos un punto del camino candidato no esta traccionado. Si todo el camino esta comprimido, no existe traccion capaz de abrir una grieta en Modo I; verifique el sentido de las cargas aplicadas en el archivo `.inp` y la orientacion del camino. Si el camino empieza traccionado cerca del concentrador pero penetra en una zona comprimida, esa longitud no puede iniciarse segun el criterio puntual; acote la longitud maxima evaluada para que la grieta no sobrepase la frontera de traccion.
- Tambien se devuelve `inf` si Abaqus no puede extraer las tensiones sobre el camino (`VisError`), por ejemplo cuando el camino queda fuera del modelo.
- Las versiones anteriores dividian por un `min(snn)` negativo en el segundo caso y devolvian un factor negativo.

1.3. Recalculo del modelo sin grieta tras modificar el archivo .inp
--------------------------------------------------------------------------------
Comportamiento:
FFMcracking guarda una huella SHA-256 del contenido del archivo `.inp` y del nombre del paso de carga en `<jobName>-without.key`, junto a `<jobName>-without.odb` en `outRoute`. El ODB sin grieta solo se reutiliza si la huella guardada coincide. Tras cambiar la malla, la geometria, las cargas o el nombre del paso, se borran los ficheros `-without` anteriores y el job sin grieta se resuelve de nuevo.

Notas:
- La huella se escribe solo cuando el job sin grieta termina correctamente, lo que se comprueba con la linea `THE ANALYSIS HAS COMPLETED SUCCESSFULLY` del fichero `.sta`. Un ODB sin fichero `.key` coincidente, como uno generado por una version anterior o por un job abortado, se recalcula.
- La huella cubre el propio archivo `.inp`. Los ficheros incluidos con `*INCLUDE` no se tienen en cuenta; limpie `compFiles/` despues de modificarlos.

1.4. Sensibilidad numerica en el calculo de RE
--------------------------------------------------------------------------------
Sintoma:
Para longitudes de grieta extremadamente cortas (por ejemplo, l < 0.05 mm), los valores de RE o t_EC presentan oscilaciones o signos anomalos.

Causa:
El termino de reciprocidad de Betti (RE) calcula la diferencia entre los productos de fuerza y desplazamiento en el estado con grieta y sin grieta. Cuando la fisura es diminuta, ambos estados son casi identicos y la resta cancela cifras significativas.

Solucion:
- Evite fijar cotas inferiores de busqueda (L_min) inferiores a un elemento de malla en el frente de grieta.
- Estudie la sensibilidad a la malla y a la precisión numérica; compruebe la configuración del solver de Abaqus para el caso concreto. El código actual solicita `nodalOutputPrecision=FULL`, lo que no establece por sí solo la precisión de resolución.

1.5. Colisiones de sesiones o recursos sucios en CAE
--------------------------------------------------------------------------------
Sintoma:
Errores al invocar `session.Path` o `session.viewports` indicando que el elemento ya existe o no se encuentra disponible.

Causa:
Interrupciones intermedias pueden dejar objetos huerfanos en la memoria de la sesion grafica.

Solucion:
Una sesión nueva de Abaqus, incluida una ejecución con `abaqus cae noGUI=...`, puede ayudar a aislar objetos residuales. Compruebe también que los archivos no estén abiertos en otra sesión.

================================================================================
Navegacion: [Anterior: Ejemplo 2](../04-guias-y-ejemplos/03-ejemplo-2-optimizacion-longitud.md) | [Portada Wiki](../index.md) | [Siguiente: Guia de Desarrollo](02-guia-desarrollo-y-extensiones.md)
================================================================================
