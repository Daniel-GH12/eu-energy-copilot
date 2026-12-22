"""Generate verifiable, multi-page structured regulatory PDFs for the RAG corpus."""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF


class _RegulatoryPDF(FPDF):
    def __init__(self, doc_header: str) -> None:
        super().__init__()
        self._doc_header = doc_header
        self.set_auto_page_break(auto=True, margin=18)

    def header(self) -> None:
        self.set_font("Helvetica", "B", 9)
        self.cell(0, 8, self._doc_header, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def add_section(self, heading: str, paragraphs: list[str]) -> None:
        self.set_font("Helvetica", "B", 12)
        self.multi_cell(0, 7, heading)
        self.ln(1)
        self.set_font("Helvetica", "", 10)
        for para in paragraphs:
            self.multi_cell(0, 5.5, para)
            self.ln(2)


def build_pdfs(output_dir: Path | str = Path("data/corpus/pdfs")) -> list[Path]:
    """Create structured multi-page EU & CNMC regulatory PDFs deterministically."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # PDF 1: EU Regulation 2024/1747 (3 structured pages)
    pdf1_path = out / "eu_regulation_2024_1747_emd_reform.pdf"
    pdf1 = _RegulatoryPDF("Regulation (EU) 2024/1747 - Electricity Market Design Reform")
    pdf1.add_page()
    pdf1.add_section(
        "1. Overview and Objectives of Regulation (EU) 2024/1747",
        [
            "Regulation (EU) 2024/1747 entered into force on 16 July 2024, amending Regulations (EU) 2019/942 and (EU) 2019/943 to reform the European Union Electricity Market Design (EMD). Its core purpose is to shield European households and industrial consumers from fossil-fuel price spikes while preserving the efficiency of short-term marginal day-ahead and intraday markets (SDAC and SIDC).",
            "Rather than abolishing marginal wholesale pricing, the reform reinforces long-term hedging instruments, non-fossil flexibility incentives, and consumer protection safeguards across all EU Member States.",
        ],
    )
    pdf1.add_section(
        "2. Two-Way Contracts for Difference (CfDs) and PPAs",
        [
            "Article 19d establishes that direct public price support schemes for new investments in non-fossil electricity generation (wind, solar PV, geothermal, hydropower without reservoir, and nuclear energy) must take the form of two-way Contracts for Difference (CfDs) or equivalent schemes with identical effects.",
            "Under a two-way CfD, generators receive a minimum revenue guarantee when wholesale market prices fall below the strike price, and return excess revenues to the state when wholesale prices exceed the upper cap. Member States may redistribute returned CfD revenues to final electricity consumers to alleviate bill pressure.",
            "Article 19a requires Member States to remove unjustified barriers to Power Purchase Agreements (PPAs), including enabling state-backed credit guarantees for small and medium-sized enterprises seeking long-term renewable contracts.",
        ],
    )

    pdf1.add_page()
    pdf1.add_section(
        "3. Non-Fossil Flexibility and Peak-Shaving Products",
        [
            "To integrate increasing shares of variable solar and wind generation, Regulation (EU) 2024/1747 requires Member States to assess national flexibility needs every two years and set indicative national objectives for non-fossil flexibility, specifically demand response and battery or pumped-hydro energy storage.",
            "Transmission System Operators (TSOs) may procure dedicated peak-shaving products during declared electricity price crises to reduce electricity consumption during peak evening hours when gas-fired generation typically sets the marginal clearing price.",
        ],
    )
    pdf1.add_section(
        "4. Regional or EU-Wide Electricity Price Crisis Mechanism",
        [
            "Article 66a empowers the Council, upon a Commission proposal, to declare a regional or Union-wide electricity price crisis when very high average wholesale electricity prices (at least 2.5 times the five-year average and at least 180 EUR/MWh for six months) or sharp retail price increases (at least 70% for three months) occur.",
            "During a formally declared price crisis, Member States may temporarily introduce targeted regulated retail prices below cost for households (covering up to 80% of median consumption) and SMEs (up to 70% of previous consumption), while maintaining incentives for demand reduction.",
        ],
    )

    pdf1.add_page()
    pdf1.add_section(
        "5. Consumer Rights, Fixed-Term Contracts, and Energy Sharing",
        [
            "Suppliers with more than 200,000 final customers must offer both fixed-term, fixed-price electricity supply contracts of at least one year and dynamic price contracts linked to spot markets, allowing consumers to select their preferred balance of stability and hourly responsiveness.",
            "Consumers also gain strengthened rights to hold multiple supply contracts simultaneously behind a single connection point (for example, separating heat-pump or EV charging meters) and to participate in local energy sharing schemes without discriminatory network charges.",
        ],
    )
    pdf1.output(str(pdf1_path))
    created.append(pdf1_path)

    # PDF 2: CNMC PVPC Billing, Bono Social & 2.0TD Power Optimization (2 structured pages)
    pdf2_path = out / "cnmc_bono_social_and_pvpc_billing_guide.pdf"
    pdf2 = _RegulatoryPDF("Guia CNMC - Factura PVPC, Bono Social y Optimizacion 2.0TD")
    pdf2.add_page()
    pdf2.add_section(
        "1. Componentes de la factura electrica regulada PVPC",
        [
            "La factura electrica de un consumidor acogido al PVPC bajo la tarifa 2.0TD se estructura en dos terminos principales mas impuestos: el termino fijo de potencia contratada (expresado en EUR/kW y ano, diferenciado en P1 Punta y P2 Valle) y el termino variable de energia consumida (kWh multiplicados por el precio horario PVPC publicado por REE en ESIOS).",
            "Sobre la suma de potencia, energia y alquiler de equipo de medida (contador inteligente telegestionado) se aplican el Impuesto Especial sobre la Electricidad (IEE) y el Impuesto sobre el Valor Anadido (IVA).",
        ],
    )
    pdf2.add_section(
        "2. Bono Social electrico y requisitos de acceso",
        [
            "El Bono Social electrico es un descuento directo en la factura dirigido a consumidores vulnerables, vulnerables severos y en riesgo de exclusion social. Para solicitarlo es obligatorio tener contratada la tarifa regulada PVPC en la vivienda habitual con una Comercializadora de Referencia (COR) y disponer de una potencia contratada igual o inferior a 10 kW.",
            "El descuento se aplica tanto sobre el termino de potencia como sobre el termino de energia hasta los limites anuales de consumo bonificado establecidos segun la unidad de convivencia (por ejemplo, 1.587 kWh/ano para unidad sin menores, 2.222 kWh/ano con un menor y 4.761 kWh/ano para familias numerosas).",
        ],
    )

    pdf2.add_page()
    pdf2.add_section(
        "3. Optimizacion de potencia contratada en dos periodos (P1 y P2)",
        [
            "La tarifa 2.0TD permite contratar dos potencias diferentes: una potencia en periodo P1 (Punta y Llano, de lunes a viernes de 08:00 a 24:00) y una potencia superior en periodo P2 (Valle, madrugadas de 00:00 a 08:00, fines de semana y festivos nacionales), donde el coste regulado por kW contratado es muy reducido.",
            "Esta flexibilidad resulta especialmente util para hogares con cargador de vehiculo electrico o acumuladores termicos nocturnos, ya que pueden mantener una potencia ajustada en P1 (por ejemplo, 3,45 kW) y elevar P2 (por ejemplo, a 6,9 kW) a un coste fijo marginal.",
        ],
    )
    pdf2.add_section(
        "4. Diferencias entre PVPC y mercado libre",
        [
            "Mientras el PVPC traslada mensualmente la media ponderada horaria de la mezcla de Spot OMIE y futuros OMIP fijada por el RD 446/2023 sin permanencia ni servicios adicionales obligatorios, el mercado libre ofrece precios fijos anuales o tarifas planas pactadas libremente con cada comercializadora.",
            "La CNMC publica un comparador oficial de ofertas de energia para que los consumidores contrasten el coste anual estimado de las ofertas del mercado libre frente al historico reciente del PVPC antes de cambiar de contrato.",
        ],
    )
    pdf2.output(str(pdf2_path))
    created.append(pdf2_path)
    return created


if __name__ == "__main__":
    paths = build_pdfs()
    for p in paths:
        print(f"Generated regulatory PDF: {p}")
