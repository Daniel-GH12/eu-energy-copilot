# Guía Técnica REE / ESIOS: Metodología del PVPC y Servicios de Ajuste

## 1. Publicación oficial en ESIOS y transparencia horaria
Red Eléctrica de España (REE), como Operador del Sistema (OS), calcula y publica diariamente los precios horarios del PVPC para el día siguiente (día D) a las **20:15 horas CET** del día D-1 a través de la plataforma oficial **ESIOS** (Sistema de Información del Operador del Sistema), bajo el **indicador 1001** (Término de facturación de energía activa del PVPC 2.0TD).

Los consumidores y comercializadoras pueden consultar los 24 valores horarios (23 o 25 en días de cambio de hora) desglosados por componente en la API pública y portal web de ESIOS.

## 2. Desglose de componentes del precio horario PVPC
Cada precio horario del PVPC expresado en €/MWh (o €/kWh) integra cuatro bloques principales:

1. **Coste de producción de energía (`CP_h`):** combina el precio indexado de energía (mezcla de Spot OMIE diario/intradiario y cesta de futuros OMIP según RD 446/2023), los **servicios de ajuste del sistema**, los pagos por capacidad, la retribución a los operadores OMIE y REE, y la financiación del Fondo Nacional de Eficiencia Energética (FNEE).
2. **Coeficiente de pérdidas de red (`PERD_h`):** ajusta el coste de producción para reflejar las pérdidas técnicas de energía en transporte y distribución hasta el punto de suministro en baja tensión (2.0TD), que habitualmente incrementan el coste de la energía en torno a un 10 %-14 % según la hora y la demanda.
3. **Peajes de acceso y cargos regulados (`FEU_p`):** término de energía de los peajes CNMC y cargos MITECO correspondiente al periodo tarifario (P1, P2 o P3) de la hora `h`.
4. **Margen de comercialización (`CCV`):** coste fijo regulado de comercialización aplicado sobre el término de potencia contratada (€/kW·año) para cubrir la gestión comercial de las Comercializadoras de Referencia.

## 3. Servicios de ajuste del sistema y alta penetración renovable
Los servicios de ajuste del sistema gestionados por REE garantizan en tiempo real la seguridad de suministro y el equilibrio entre generación y demanda mediante tres mecanismos clave:
- **Solución de restricciones técnicas:** redespacho de centrales para evitar sobrecargas en líneas o resolver déficits de control de tensión.
- **Bandas y energías de regulación (secundaria aFRR y terciaria mFRR):** reservas rápidas para compensar desvíos imprevistos de demanda o de previsión eólica y solar.
- **Gestión de desvíos:** liquidación de diferencias entre los programas casados en OMIE y la medida real.

Un fenómeno relevante del sistema eléctrico ibérico en 2024 y 2025 es que, durante las horas centrales de primavera con precios Spot OMIE muy bajos o de 0 €/MWh por elevada producción solar y eólica, el coste unitario de los **servicios de ajuste** puede incrementarse temporalmente porque REE debe acoplar ciclos combinados o centrales síncronas por restricciones técnicas de control de tensión e inercia del sistema. Por ello, incluso cuando el precio Spot es 0 €/MWh, el PVPC nunca llega a ser cero.
