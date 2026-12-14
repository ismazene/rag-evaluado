import pytest

from app.evaluation.runner import content_tokens, reference_recall


@pytest.mark.parametrize('prediction, reference, expected', [
    ('La prueba gratuita admite hasta 5 miembros.', '5 miembros', 1.0),
    ('Con tokens Bearer.', 'Con tokens Bearer', 1.0),
    ('Se autentica mediante tokens Bearer [S1].', 'Con tokens Bearer', 1.0),
    ('Los identificadores empiezan con /v1.', 'ORB-', 0.0),
    ('Soporta CSV.', 'CSV y JSON', 0.5),
    ('No distingue entre mayúsculas y minúsculas.', 'No, no distingue entre mayúsculas y minúsculas', 1.0),
    ('Sí distingue entre mayúsculas y minúsculas.', 'No, no distingue entre mayúsculas y minúsculas', 0.8),
])
def test_reference_recall(prediction, reference, expected):
    assert reference_recall(prediction, reference) == pytest.approx(expected)


def test_content_tokens_drop_only_filler():
    assert content_tokens('De lunes a viernes') == {'lunes', 'viernes'}
    assert 'no' in content_tokens('No, no distingue')
