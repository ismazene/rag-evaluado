"""Genera clinica_veterinaria.pdf (2 páginas) para el conjunto de validación.

Uso: python evals/holdout/generar_pdf.py   (requiere reportlab, solo para regenerar el PDF)
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

PAGINA_1 = [
    ('h1', 'Clínica Veterinaria Alba: información para clientes'),
    ('p', 'La Clínica Veterinaria Alba es un centro ficticio creado como conjunto de validación. Ningún dato es real.'),
    ('h2', 'Consultas'),
    ('p', 'La consulta general cuesta 35 euros y dura aproximadamente 20 minutos. La primera consulta de un cachorro '
          'incluye una revisión completa y el plan de vacunación. Las citas se piden por teléfono o en la recepción.'),
    ('h2', 'Urgencias'),
    ('p', 'El servicio de urgencias funciona las 24 horas, todos los días del año. Fuera del horario de consulta, '
          'la atención de urgencia tiene un recargo de 40 euros.'),
    ('h2', 'Horario de consulta'),
    ('p', 'De lunes a viernes, de 09:00 a 20:00. Los sábados, de 10:00 a 13:00.'),
]
PAGINA_2 = [
    ('h2', 'Vacunas y microchip'),
    ('p', 'La vacuna antirrábica es obligatoria para perros y se renueva cada año. La implantación del microchip '
          'cuesta 30 euros e incluye el registro en la base de datos autonómica.'),
    ('h2', 'Hospitalización'),
    ('p', 'Cada día de hospitalización cuesta 45 euros. Las visitas a animales hospitalizados se permiten de 17:00 a '
          '18:00, con un máximo de dos personas por animal.'),
    ('h2', 'Pagos y cancelaciones'),
    ('p', 'Se acepta pago en efectivo, con tarjeta y mediante Bizum. Las citas deben cancelarse con al menos 24 horas '
          'de antelación; si no, se cobra el 50 % de la consulta.'),
]


def bloques(items, styles):
    estilo = {'h1': styles['Title'], 'h2': styles['Heading2'], 'p': styles['BodyText']}
    out = []
    for kind, text in items:
        out += [Paragraph(text, estilo[kind]), Spacer(1, 6)]
    return out


def main() -> None:
    styles = getSampleStyleSheet()
    destino = Path(__file__).with_name('clinica_veterinaria.pdf')
    doc = SimpleDocTemplate(str(destino), pagesize=A4, title='Clínica Veterinaria Alba', invariant=True)
    doc.build(bloques(PAGINA_1, styles) + [PageBreak()] + bloques(PAGINA_2, styles))
    print(destino)


if __name__ == '__main__':
    main()
