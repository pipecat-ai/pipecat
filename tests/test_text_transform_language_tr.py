#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Turkish: what each transform should say, for a native speaker to review."""

import pytest

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages import Turkish
from tests.text_transform_language_helpers import TRANSFORMS, case_params, categories_with_cases

TR = Language.TR

CASES = {
    "expand_numbers": [
        (TR, "Bakiye 2.500", "Bakiye iki bin beş yüz"),
        (TR, "12,05", "on iki virgül sıfır beş"),
        (TR, "1.250.000 kişi", "bir milyon iki yüz elli bin kişi"),
        (TR, "1000 kişi", "bin kişi"),
        (TR, "-5 derece", "eksi beş derece"),
        (TR, "2026'daki", "iki bin yirmi altıdaki"),
        (TR, "4'e bölün", "dörde bölün"),
        (TR, "10'luk", "onluk"),
        (TR, "100'lük", "yüzlük"),
        (TR, "Sürüm 1.2.3", "Sürüm 1.2.3"),
        (TR, "2-3 gün içinde", "iki ila üç gün içinde"),
        (TR, "10 - 15 kişi", "on ila on beş kişi"),
        (TR, "Sayfa 2-3", "Sayfa iki-üç"),
    ],
    "expand_numbers(digit_cutoff=2025)": [
        (TR, "Kod 2030", "Kod 2 0 3 0"),
    ],
    "expand_percentages": [
        (TR, "%18 KDV", "yüzde on sekiz KDV"),
        (TR, "%50 indirim var.", "yüzde elli indirim var."),
        (TR, "%20'si", "yüzde yirmisi"),
        (TR, "%37,5'lik", "yüzde otuz yedi virgül beşlik"),
        (TR, "%3,25'ten", "yüzde üç virgül iki beşten"),
        (TR, "12,5%'lik", "yüzde on iki virgül beşlik"),
        (TR, "%5-10 indirim", "yüzde beş ila on indirim"),
        (TR, "% 12,5'lik", "yüzde on iki virgül beşlik"),
        (TR, "5-10% indirim", "yüzde beş ila on indirim"),
    ],
    "expand_percentages(read_trailing_zeros=True)": [
        (TR, "%1,10", "yüzde bir virgül bir sıfır"),
    ],
    "expand_currency": [
        (TR, "Bakiye 2.500 TL.", "Bakiye iki bin beş yüz Türk lirası."),
        (
            TR,
            "Toplam 1.250,75 TL",
            "Toplam bin iki yüz elli Türk lirası yetmiş beş kuruş",
        ),
        (TR, "Fiyat 12,50 €.", "Fiyat on iki avro elli sent."),
        (TR, "25TL, $25 ve 25$", "yirmi beş Türk lirası, yirmi beş dolar ve yirmi beş dolar"),
        (TR, "₺5 ve £10", "beş Türk lirası ve on sterlin"),
        (TR, "$2,5 milyon", "iki virgül beş milyon dolar"),
        (TR, "25 TL'den", "yirmi beş Türk lirasından"),
        (TR, "25 TL'ye", "yirmi beş Türk lirasına"),
        (TR, "25 TL'm", "yirmi beş Türk liram"),
        (TR, "25,50 TL'm", "yirmi beş Türk lirası elli kuruşum"),
        (TR, "600 TL'dir", "altı yüz Türk lirasıdır"),
        (TR, "100 TL'lik", "yüz Türk liralık"),
        (TR, "5 TLX", "5 TLX"),
        (TR, "2,5 milyon TL", "iki virgül beş milyon Türk lirası"),
        (TR, "1 234,50 TL", "bin iki yüz otuz dört Türk lirası elli kuruş"),
        (TR, "Fiyat 2.50 TL", "Fiyat iki Türk lirası elli kuruş"),
        (TR, "Fiyat 1.250 TL", "Fiyat bin iki yüz elli Türk lirası"),
        (TR, "1 bin TL", "bin Türk lirası"),
        (TR, "10-15 TL", "on ila on beş Türk lirası"),
    ],
    "expand_units": [
        (TR, "5 km yürüyün.", "beş kilometre yürüyün."),
        (TR, "5kg", "beş kilogram"),
        (TR, "5 kg'lık", "beş kilogramlık"),
        (TR, "3 GB'lık", "üç gigabaytlık"),
        (TR, "10-15 km", "on ila on beş kilometre"),
        (TR, "5 km/h", "beş kilometre saat"),
        (TR, "5 m/s", "beş metre saniye"),
        (TR, "25 °C", "yirmi beş derece Santigrat"),
        (TR, "2,5 km", "iki virgül beş kilometre"),
        (TR, "5 dk ve 30 sn", "beş dakika ve otuz saniye"),
        (TR, "5 km/sa", "beş kilometre saat"),
        (TR, "75 kW'tan", "yetmiş beş kilovattan"),
        (TR, "10 kWh'ten", "on kilovat saatten"),
        (TR, "120 m²", "yüz yirmi metrekare"),
        (TR, "5V", "beş volt"),
    ],
    "email_to_speech": [
        (TR, "ali@firma.com", "ali et firma nokta kom"),
        (TR, "ali@firma.com.tr", "ali et firma nokta kom nokta te re"),
        (TR, "a_b-c+d@x.com", "a alt çizgi b tire c artı d et x nokta kom"),
    ],
    "normalize_dates": [
        (TR, "Son ödeme tarihi 05.03.2026", "Son ödeme tarihi beş Mart iki bin yirmi altı"),
        (TR, "Son ödeme 05.03.2026", "Son ödeme 05.03.2026"),
        (TR, "Teslim 15.07.2026 tarihinde", "Teslim on beş Temmuz iki bin yirmi altı tarihinde"),
        (TR, "05.03.2026'da", "beş Mart iki bin yirmi altıda"),
        (TR, "tarih 03/04/2026", "tarih üç Nisan iki bin yirmi altı"),
        (TR, "tarih 2026-12-31'de", "tarih otuz bir Aralık iki bin yirmi altıda"),
        (TR, "31.02.2026", "31.02.2026"),
    ],
    "normalize_times": [
        (TR, "saat 14:30", "saat on dört otuz"),
        (TR, "14.30'da", "on dört otuzda"),
        (TR, "Saat 14.30", "Saat on dört otuz"),
        (TR, "Oran 3.45 oldu", "Oran 3.45 oldu"),
        (TR, "13:00-17:00", "on üç ila on yedi"),
        (TR, "13:00-17:00 arası açık", "on üç ile on yedi arası açık"),
        (TR, "09:05", "dokuz sıfır beş"),
        (TR, "09:05'te", "dokuz sıfır beşte"),
        (TR, "14.00'te", "on dörtte"),
        (TR, "25:00", "25:00"),
    ],
    "expand_ordinals": [
        (TR, "Lütfen 3. taksiti ödeyin.", "Lütfen üçüncü taksiti ödeyin."),
        (TR, "12. katında", "on ikinci katında"),
        (TR, "4. kat", "dördüncü kat"),
        (TR, "50. madde", "ellinci madde"),
        (TR, "XXI. yüzyılın", "yirmi birinci yüzyılın"),
        (TR, "Sıra 2. Peki?", "Sıra 2. Peki?"),
        (TR, "2026. yıl", "2026. yıl"),
        (TR, "245. sokak", "iki yüz kırk beşinci sokak"),
    ],
    "expand_abbreviations": [
        (TR, "KDV'den", "katma değer vergisinden"),
        (TR, "Dr. Yılmaz", "doktor Yılmaz"),
        (TR, "TBMM'de", "te be me mede"),
        (TR, "KDVSIZ", "KDVSIZ"),
    ],
    "VoiceFormatter": [
        (TR, "**%50** indirim, 5 km", "yüzde elli indirim, beş kilometre"),
    ],
    "VoiceFormatter(all)": [
        (
            TR,
            "Toplam 1.250,75 TL, %18 KDV dahil.",
            "Toplam bin iki yüz elli Türk lirası yetmiş beş kuruş, "
            "yüzde on sekiz katma değer vergisi dahil.",
        ),
        (
            TR,
            "Son ödeme tarihi 05.03.2026, saat 14:30.",
            "Son ödeme tarihi beş Mart iki bin yirmi altı, saat on dört otuz.",
        ),
    ],
}


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "language", "written", "spoken"), case_params(CASES))
async def test_case(transform, language, written, spoken):
    assert await TRANSFORMS[transform](written, "*", language) == spoken


def test_every_category_turkish_writes_has_cases():
    assert Turkish.categories <= categories_with_cases(CASES)
