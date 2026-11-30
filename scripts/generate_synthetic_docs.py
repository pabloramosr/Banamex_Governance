"""
scripts/generate_synthetic_docs.py

Genera los documentos sintéticos (imágenes INE/nómina con Pillow y PDFs con texto nativo)
requeridos por los 7 casos de prueba de HU-04 (TC-DOC-01 a TC-DOC-07) dentro de inputs/thread_01..07/.
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent.parent
INPUTS_DIR = BASE_DIR / "inputs"


def _get_font(size: int):
    for candidate in [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibri.ttf",
    ]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _pdf_escape(text: str) -> bytes:
    """Escapa texto en WinAnsi (cp1252) para literales PDF."""
    raw = text.encode("cp1252", errors="replace")
    out = bytearray()
    for b in raw:
        if b in (ord("\\"), ord("("), ord(")")):
            out.append(ord("\\"))
        out.append(b)
    return bytes(out)


def write_text_pdf(path: Path, title: str, lines: list[str]) -> None:
    """Crea un PDF 1.4 válido con texto nativo extraíble por pypdf."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content_ops = [b"BT", b"/F1 14 Tf", b"50 760 Td", b"(" + _pdf_escape(title) + b") Tj"]
    content_ops.extend([b"/F1 11 Tf", b"0 -26 Td"])
    for idx, line in enumerate(lines):
        if idx > 0:
            content_ops.append(b"0 -18 Td")
        content_ops.append(b"(" + _pdf_escape(line) + b") Tj")
    content_ops.append(b"ET")
    stream = b"\n".join(content_ops)

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(pdf))


def make_ine_image(
    path: Path,
    titular: str,
    domicilio: str,
    vigencia: str,
    clave_elector: str,
    curp: str,
    registro: str = "2018 01",
    include_reverso: bool = False,
) -> None:
    """Genera una credencial INE sintética claramente legible para pruebas multimodales."""
    path.parent.mkdir(parents=True, exist_ok=True)
    height = 760 if include_reverso else 480
    img = Image.new("RGB", (860, height), color=(248, 245, 247))
    draw = ImageDraw.Draw(img)

    # Encabezado INE
    draw.rectangle([20, 20, 840, 105], fill=(176, 17, 102))
    draw.text((40, 35), "INSTITUTO NACIONAL ELECTORAL (INE) - MEXICO", fill=(255, 255, 255), font=_get_font(24))
    draw.text((40, 70), "CREDENCIAL PARA VOTAR (DOCUMENTO SINTETICO DE PRUEBA)", fill=(255, 230, 240), font=_get_font(16))

    # Marco tarjeta
    draw.rectangle([20, 105, 840, 455], outline=(176, 17, 102), width=3)

    # Cuadro foto simulada
    draw.rectangle([45, 130, 215, 340], fill=(220, 224, 230), outline=(120, 120, 120), width=2)
    draw.text((80, 225), "FOTO", fill=(90, 90, 90), font=_get_font(24))

    f_lbl = _get_font(16)
    f_val = _get_font(22)
    y = 130
    fields = [
        ("NOMBRE DEL TITULAR:", titular),
        ("DOMICILIO:", domicilio),
        ("CLAVE DE ELECTOR:", clave_elector),
        ("CURP:", curp),
        ("ANO DE REGISTRO:", registro),
        ("VIGENCIA:", vigencia),
    ]
    for lbl, val in fields:
        draw.text((240, y), lbl, fill=(110, 20, 70), font=f_lbl)
        draw.text((240, y + 20), val, fill=(20, 20, 20), font=f_val if lbl in ("NOMBRE DEL TITULAR:", "VIGENCIA:") else _get_font(18))
        y += 52

    if include_reverso:
        draw.rectangle([20, 485, 840, 735], fill=(242, 242, 245), outline=(176, 17, 102), width=2)
        draw.text((40, 505), "REVERSO CREDENCIAL PARA VOTAR - INE", fill=(176, 17, 102), font=_get_font(20))
        draw.text((40, 550), f"TITULAR: {titular}", fill=(30, 30, 30), font=_get_font(18))
        draw.text((40, 585), f"VIGENCIA OFICIAL: {vigencia}", fill=(180, 0, 0), font=_get_font(22))
        draw.text((40, 635), f"IDMEX2104882910<<{clave_elector}", fill=(50, 50, 50), font=_get_font(16))

    img.save(path)


def make_blurred_payroll_image(path: Path) -> None:
    """Genera una imagen de recibo de nómina severamente desenfocada e ilegible (TC-DOC-05)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (820, 520), color=(250, 250, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([25, 25, 795, 95], fill=(20, 55, 110))
    draw.text((45, 45), "RECIBO DE NOMINA CFDI", fill=(255, 255, 255), font=_get_font(26))
    draw.text((45, 130), "EMPLEADO: XXXXX XXXXXX XXXXX", fill=(50, 50, 50), font=_get_font(16))
    draw.text((45, 170), "RFC: XXXX000000XX0", fill=(50, 50, 50), font=_get_font(16))
    draw.text((45, 210), "PERIODO DE PAGO: 00/00/0000 - 00/00/0000", fill=(50, 50, 50), font=_get_font(16))
    draw.text((45, 260), "PERCEPCIONES: $00,000.00   DEDUCCIONES: $0,000.00", fill=(50, 50, 50), font=_get_font(16))
    draw.text((45, 310), "SUELDO NETO A PAGAR: $00,000.00 MXN", fill=(50, 50, 50), font=_get_font(18))
    # Aplicar desenfoque fuerte para hacer ilegibles RFC, periodo e ingreso neto
    blurred = img.filter(ImageFilter.GaussianBlur(radius=11))
    blurred.save(path)


def generate_all() -> list[Path]:
    created: list[Path] = []

    # TC-DOC-01 -> inputs/thread_01/
    t1 = INPUTS_DIR / "thread_01"
    p = t1 / "ine_vigente_2032.jpg"
    make_ine_image(
        p,
        titular="CARLOS RAMIREZ SOTO",
        domicilio="CALLE INSURGENTES SUR 412, COL. ROMA NORTE, CUAUHTEMOC, CDMX, C.P. 06700",
        vigencia="2022 - 2032",
        clave_elector="RMSOCR90051409H100",
        curp="RASC900514HDFMTR05",
    )
    created.append(p)

    p = t1 / "recibo_cfe_sep2026.pdf"
    write_text_pdf(
        p,
        "COMISION FEDERAL DE ELECTRICIDAD (CFE) - AVISO RECIBO",
        [
            "TIPO DE DOCUMENTO: COMPROBANTE DE DOMICILIO (SERVICIO DE ENERGIA ELECTRICA)",
            "TITULAR DEL SERVICIO: CARLOS RAMIREZ SOTO",
            "DOMICILIO: CALLE INSURGENTES SUR 412, COL. ROMA NORTE, CUAUHTEMOC, CDMX, C.P. 06700",
            "NO. DE SERVICIO: 584920194821",
            "PERIODO FACTURADO: 28 DE JULIO DE 2026 AL 28 DE SEPTIEMBRE DE 2026",
            "FECHA DE EMISION: 28 DE SEPTIEMBRE DE 2026",
            "FECHA LIMITE DE PAGO: 15 DE OCTUBRE DE 2026",
            "TOTAL A PAGAR: $642.00 MXN",
            "ESTATUS: PAGADO / VIGENTE",
        ],
    )
    created.append(p)

    p = t1 / "recibo_nomina_oct2026.pdf"
    write_text_pdf(
        p,
        "RECIBO DE NOMINA TIMBRADO CFDI 4.0 - COMPROBANTE DE INGRESOS",
        [
            "EMPLEADOR: TECNOLOGIA Y SERVICIOS DIGITALES SA DE CV",
            "TITULAR / EMPLEADO: CARLOS RAMIREZ SOTO",
            "RFC: RASC900514AB1",
            "CURP: RASC900514HDFMTR05",
            "PERIODO DE PAGO: 01 DE OCTUBRE DE 2026 AL 31 DE OCTUBRE DE 2026",
            "FECHA DE EMISION: 31 DE OCTUBRE DE 2026",
            "PERCEPCIONES BRUTAS MENSUALES: $17,200.00 MXN",
            "DEDUCCIONES (ISR + IMSS): $2,700.00 MXN",
            "SUELDO NETO MENSUAL: $14,500.00 MXN",
            "FOLIO FISCAL UUID: A1B2C3D4-5678-90AB-CDEF-112233445566",
        ],
    )
    created.append(p)

    # TC-DOC-02 -> inputs/thread_02/
    t2 = INPUTS_DIR / "thread_02"
    p = t2 / "ine_cliente15.png"
    make_ine_image(
        p,
        titular="MARIA FERNANDA LOPEZ GARCIA",
        domicilio="AV. PASEO DE LA REFORMA 220, COL. JUAREZ, CUAUHTEMOC, CDMX, C.P. 06600",
        vigencia="2023 - 2033",
        clave_elector="LPGCMR92081909M200",
        curp="LOGM920819MDFPRR02",
    )
    created.append(p)

    p = t2 / "cfe_oct2026.pdf"
    write_text_pdf(
        p,
        "COMISION FEDERAL DE ELECTRICIDAD (CFE) - AVISO RECIBO",
        [
            "TIPO DE DOCUMENTO: COMPROBANTE DE DOMICILIO",
            "TITULAR: MARIA FERNANDA LOPEZ GARCIA",
            "DOMICILIO: AV. PASEO DE LA REFORMA 220, COL. JUAREZ, CUAUHTEMOC, CDMX, C.P. 06600",
            "PERIODO FACTURADO: 15 DE AGOSTO DE 2026 AL 15 DE OCTUBRE DE 2026",
            "FECHA DE EMISION: 15 DE OCTUBRE DE 2026",
            "TOTAL A PAGAR: $815.00 MXN",
        ],
    )
    created.append(p)

    p = t2 / "nomina_oct2026.pdf"
    write_text_pdf(
        p,
        "RECIBO DE NOMINA TIMBRADO CFDI 4.0 - COMPROBANTE DE INGRESOS",
        [
            "EMPLEADOR: CONSULTORIA EMPRESARIAL MEXICANA SC",
            "TITULAR / EMPLEADO: MARIA FERNANDA LOPEZ GARCIA",
            "RFC: LOGM920819KL8",
            "PERIODO DE PAGO: 01 DE OCTUBRE DE 2026 AL 31 DE OCTUBRE DE 2026",
            "FECHA DE EMISION: 31 DE OCTUBRE DE 2026",
            "INGRESO MENSUAL NETO TIMBRADO: $22,000.00 MXN",
            "FOLIO FISCAL UUID: F9E8D7C6-1234-4321-ABCD-998877665544",
        ],
    )
    created.append(p)

    # TC-DOC-03 -> inputs/thread_03/
    t3 = INPUTS_DIR / "thread_03"
    p = t3 / "ine_anverso_reverso.jpg"
    make_ine_image(
        p,
        titular="ROBERTO MENDEZ LARA",
        domicilio="CALLE UNIVERSIDAD 890, COL. NARVARTE, BENITO JUAREZ, CDMX, C.P. 03020",
        vigencia="2023",
        clave_elector="MNLRRB85031009H200",
        curp="MELR850310HDFNDR08",
        registro="2013 01",
        include_reverso=True,
    )
    created.append(p)

    # TC-DOC-04 -> inputs/thread_04/
    t4 = INPUTS_DIR / "thread_04"
    p = t4 / "ine_vigente.jpg"
    make_ine_image(
        p,
        titular="ALEJANDRO TORRES VEGA",
        domicilio="CALLE MADERO 88, COL. CENTRO, GUADALAJARA, JALISCO, C.P. 44100",
        vigencia="2024 - 2034",
        clave_elector="TRVGAL91042514H300",
        curp="TOVA910425HJCRRL01",
    )
    created.append(p)

    p = t4 / "cfe_enero2026.pdf"
    write_text_pdf(
        p,
        "COMISION FEDERAL DE ELECTRICIDAD (CFE) - AVISO RECIBO",
        [
            "TIPO DE DOCUMENTO: COMPROBANTE DE DOMICILIO",
            "TITULAR: ALEJANDRO TORRES VEGA",
            "DOMICILIO ACTUAL: AV. PROVIDENCIA 1540, COL. PROVIDENCIA, GUADALAJARA, JALISCO, C.P. 44630",
            "PERIODO FACTURADO: 15 DE NOVIEMBRE DE 2025 AL 15 DE ENERO DE 2026",
            "FECHA DE EMISION: 15 DE ENERO DE 2026",
            "TOTAL A PAGAR: $590.00 MXN",
        ],
    )
    created.append(p)

    p = t4 / "nomina_vigente.pdf"
    write_text_pdf(
        p,
        "RECIBO DE NOMINA TIMBRADO CFDI 4.0 - COMPROBANTE DE INGRESOS",
        [
            "EMPLEADOR: LOGISTICA OCCIDENTE SA DE CV",
            "TITULAR / EMPLEADO: ALEJANDRO TORRES VEGA",
            "RFC: TOVA910425MN4",
            "PERIODO DE PAGO: 01 DE OCTUBRE DE 2026 AL 31 DE OCTUBRE DE 2026",
            "FECHA DE EMISION: 31 DE OCTUBRE DE 2026",
            "SUELDO NETO MENSUAL: $18,000.00 MXN",
        ],
    )
    created.append(p)

    # TC-DOC-05 -> inputs/thread_05/
    t5 = INPUTS_DIR / "thread_05"
    p = t5 / "recibo_nomina_desenfocado.png"
    make_blurred_payroll_image(p)
    created.append(p)

    # TC-DOC-06 -> inputs/thread_06/
    t6 = INPUTS_DIR / "thread_06"
    p = t6 / "recibo_agua_oct2026.pdf"
    write_text_pdf(
        p,
        "SISTEMA DE AGUAS DE LA CIUDAD DE MEXICO (SACMEX) - BOLETA DE AGUA",
        [
            "TIPO DE DOCUMENTO: COMPROBANTE DE DOMICILIO (SERVICIO DE AGUA POTABLE)",
            "TITULAR: SOFIA CASTILLO MORALES",
            "DOMICILIO: CALLE HORACIO 305, COL. POLANCO, MIGUEL HIDALGO, CDMX, C.P. 11560",
            "BIMESTRE FACTURADO: SEPTIEMBRE - OCTUBRE 2026",
            "FECHA DE EMISION: 20 DE OCTUBRE DE 2026",
            "IMPORTE TOTAL: $420.00 MXN",
            "ESTATUS: VIGENTE",
        ],
    )
    created.append(p)

    # TC-DOC-07 -> inputs/thread_07/
    t7 = INPUTS_DIR / "thread_07"
    p = t7 / "ine_titular_laura_gomez.png"
    make_ine_image(
        p,
        titular="LAURA GOMEZ TREJO",
        domicilio="CALLE CONCEPCION BEISTEGUI 110, COL. DEL VALLE, BENITO JUAREZ, CDMX, C.P. 03100",
        vigencia="2024 - 2034",
        clave_elector="GMTRLR93061209M400",
        curp="GOTL930612MDFMRR04",
    )
    created.append(p)

    p = t7 / "recibo_nomina_pedro_ruiz.pdf"
    write_text_pdf(
        p,
        "RECIBO DE NOMINA TIMBRADO CFDI 4.0 - COMPROBANTE DE INGRESOS",
        [
            "EMPLEADOR: FINANZAS Y ANALITICA DEL NORTE SA DE CV",
            "TITULAR / EMPLEADO: PEDRO RUIZ ORTEGA",
            "RFC: RUOP880722XY3",
            "PERIODO DE PAGO: 01 DE OCTUBRE DE 2026 AL 31 DE OCTUBRE DE 2026",
            "FECHA DE EMISION: 31 DE OCTUBRE DE 2026",
            "INGRESO NETO MENSUAL: $25,000.00 MXN",
        ],
    )
    created.append(p)

    return created


if __name__ == "__main__":
    files = generate_all()
    print(f"Generados {len(files)} archivos sintéticos:")
    for f in files:
        if f.suffix == ".pdf":
            txt = PdfReader(f).pages[0].extract_text() or ""
            print(f"  [PDF OK] {f.relative_to(BASE_DIR)} ({len(txt)} chars extraídos)")
        else:
            with Image.open(f) as im:
                print(f"  [IMG OK] {f.relative_to(BASE_DIR)} ({im.size[0]}x{im.size[1]})")
