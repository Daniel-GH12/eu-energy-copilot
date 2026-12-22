# Reglas del Mercado Diario OMIE (MIBEL) y Acoplamiento Europeo SDAC

## 1. Funcionamiento del mercado diario MIBEL y algoritmo EUPHEMIA
OMIE (Operador del Mercado Ibérico de Energía) gestiona el mercado diario e intradiario de electricidad en la Península Ibérica (España y Portugal, zona **MIBEL**). El mercado diario está integrado en el **Acoplamiento Único Diario Europeo (SDAC, Single Day-Ahead Coupling)**, que sincroniza las ofertas de compra y venta de electricidad de toda Europa a las **12:00 CET** del día D-1 mediante el algoritmo común **EUPHEMIA**.

EUPHEMIA maximiza el bienestar social europeo teniendo en cuenta de forma simultánea las curvas de oferta y demanda de cada zona de oferta y las capacidades de intercambio disponibles en las interconexiones transfronterizas (por ejemplo, entre España y Francia, cuya capacidad comercial suele oscilar en torno a 2,8 GW). Cuando la interconexión se congestiona, el precio marginal de España y Portugal se desacopla del precio de Francia y Europa central.

## 2. Sistema de fijación de precio marginal y orden de mérito
El mercado diario europeo opera bajo un esquema **marginalista (pay-as-cleared)**:
- Las ofertas de generación se ordenan de menor a mayor coste variable (**orden de mérito**): primero las tecnologías con coste marginal cercano a cero (solar fotovoltaica, eólica, nuclear e hidráulica fluyente), seguidas por la hidráulica regulable, cogeneración y finalmente las centrales térmicas de gas de ciclo combinado (CCGT) o carbón.
- El precio de casación horario (`Spot OMIE`, en €/MWh) queda fijado por la última unidad de generación necesaria para cubrir la demanda de esa hora. Todas las tecnologías casadas cobran el mismo precio marginal.

## 3. Precios cero y precios negativos en OMIE
De conformidad con el Reglamento (UE) 2019/943 y las reglas armonizadas del SDAC, las ofertas en el mercado diario europeo admiten un rango técnico entre **-500 €/MWh y +4.000 €/MWh**. En España se registraron por primera vez **precios negativos en OMIE en abril de 2024**, impulsados por la coincidencia de elevada generación solar fotovoltaica, fuerte aportación hidráulica y eólica y una demanda moderada en horas centrales del día y fines de semana.

### 3.1 Efecto canibalización solar y curva de pato
La rápida expansión de la capacidad solar fotovoltaica en la Península Ibérica genera una pronunciada **curva de pato**:
- Entre las **11:00 y las 17:00 CET**, la abundante oferta solar desplaza a los ciclos combinados fuera de la casación, comprimiendo el precio Spot hacia 0 €/MWh o valores ligeramente negativos (fenómeno conocido como *efecto canibalización solar*).
- Al caer el sol entre las **19:00 y las 22:00 CET**, la generación fotovoltaica desciende bruscamente mientras repunta la demanda residencial, requiriendo el arranque rápido de ciclos combinados y bombeo hidráulico y provocando la **rampa vespertina** de precios Spot.
