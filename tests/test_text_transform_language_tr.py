#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Turkish: what each transform should say, for a native speaker to review."""

import pytest

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages import Turkish
from tests.text_transform_language_helpers import (
    DEFAULT_FORMATTER,
    FULL_FORMATTER,
    TRANSFORMS,
    case_params,
    categories_with_cases,
)

TR = Language.TR

CASES = {
    "expand_numbers": [
        (TR, "1 bin kişi", "1 bin kişi"),
        (TR, "1 bin 500 kişi", "1 bin beş yüz kişi"),
        (TR, "2 bin kişi", "iki bin kişi"),
        (TR, "1 milyon kişi", "bir milyon kişi"),
        (TR, "2026'dakiler", "iki bin yirmi altıdakiler"),
        (TR, "2026'dakinden", "iki bin yirmi altıdakinden"),
        (TR, "2026'nınkinden", "iki bin yirmi altınınkinden"),
        (TR, "Bakiye 2.500", "Bakiye iki bin beş yüz"),
        (TR, "12,05", "on iki virgül sıfır beş"),
        (TR, "1.250.000 kişi", "bir milyon iki yüz elli bin kişi"),
        (TR, "1000 kişi", "bin kişi"),
        (TR, "-5 derece", "eksi beş derece"),
        (TR, "2026'daki", "iki bin yirmi altıdaki"),
        (TR, "4'e bölün", "dörde bölün"),
        (TR, "2'si, 3'ü", "ikisi, üçü"),
        (TR, "2. gün, 2026. yıl", "2. gün, 2026. yıl"),
        (TR, "10'luk", "onluk"),
        (TR, "100'lük", "yüzlük"),
        (TR, "Sürüm 1.2.3", "Sürüm 1.2.3"),
        (TR, "2-3 gün içinde", "iki ila üç gün içinde"),
        (TR, "10 - 15 kişi", "on ila on beş kişi"),
        (TR, "Sayfa 2-3", "Sayfa iki-üç"),
    ],
    "expand_numbers(digit_cutoff=2025)": [
        (TR, "Kod 2030", "Kod 2 0 3 0"),
        (TR, "2026'da", "2 0 2 6'da"),
    ],
    "expand_percentages": [
        (TR, "%1000 artış", "yüzde bin artış"),
        (TR, "%12.5 faiz", "%12.5 faiz"),
        (TR, "%2.5-3.5 arası", "%2.5 ile %3.5 arası"),
        (TR, "2.5-3.5% faiz", "2.5 ila 3.5% faiz"),
        (TR, "%5-%10 indirim", "yüzde beş ila on indirim"),
        (TR, "İndirim %5-10. Sonra", "İndirim yüzde beş ila on. Sonra"),
        (TR, "Yıllık -%5 düşüş", "Yıllık eksi yüzde beş düşüş"),
        (TR, "-%5-10 arası", "eksi yüzde beş ile on arası"),
        (TR, "-%12.5 faiz", "-%12.5 faiz"),
        (TR, "%50'yken", "yüzde elliyken"),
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
        (TR, "2.50-3.50 TL", "2.50 ila üç Türk lirası elli kuruş"),
        (TR, "100 TL'yken", "yüz Türk lirasıyken"),
        (TR, "50 TL'dekiler", "elli Türk lirasındakiler"),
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
        # A scale written once applies to both amounts.
        (TR, "$2 ila $3 milyon", "iki milyon dolar ila üç milyon dolar"),
        (TR, "₺2 ila 3 milyon", "iki milyon Türk lirası ila üç milyon Türk lirası"),
        (TR, "$1.5 ila $2.5 milyon", "bir virgül beş milyon dolar ila iki virgül beş milyon dolar"),
        # Named again in other words, the amounts are left as written.
        (TR, "₺2 ila ₺3 milyon liraya", "iki Türk lirası ila ₺3 milyon liraya"),
        (TR, "25 TL'den", "yirmi beş Türk lirasından"),
        (TR, "25 TL'ye", "yirmi beş Türk lirasına"),
        (TR, "25 TL'm", "yirmi beş Türk liram"),
        (TR, "250 TL'niz", "iki yüz elli Türk liranız"),
        (TR, "25 TL'si", "yirmi beş Türk lirası"),
        (TR, "25 TL'sinden", "yirmi beş Türk lirasından"),
        (TR, "25 TL'yle", "yirmi beş Türk lirasıyla"),
        (TR, "25 TL'ydi", "yirmi beş Türk lirasıydı"),
        (TR, "25 TL'DEN", "yirmi beş Türk lirasından"),
        (TR, "25,50 TL'ye", "yirmi beş Türk lirası elli kuruşa"),
        (TR, "25,50 TL'nin", "yirmi beş Türk lirası elli kuruşun"),
        (TR, "25,50 TL'si", "yirmi beş Türk lirası elli kuruşu"),
        (TR, "5 €'u", "beş avroyu"),
        (TR, "100 TL 3 taksit", "yüz Türk lirası 3 taksit"),
        (TR, "25,50 TL'm", "yirmi beş Türk lirası elli kuruşum"),
        (TR, "600 TL'dir", "altı yüz Türk lirasıdır"),
        (TR, "100 TL'lik", "yüz Türk liralık"),
        (TR, "5 TLX", "5 TLX"),
        (TR, "2,5 milyon TL", "iki virgül beş milyon Türk lirası"),
        (TR, "1 234,50 TL", "bin iki yüz otuz dört Türk lirası elli kuruş"),
        (TR, "Fiyat 2.50 TL", "Fiyat iki Türk lirası elli kuruş"),
        (TR, "Fiyat 1.250 TL", "Fiyat bin iki yüz elli Türk lirası"),
        # The currency's name after the amount isn't said twice.
        (TR, "Fiyat $20 dolar", "Fiyat yirmi dolar"),
        (TR, "Fiyat ₺500 lira", "Fiyat ₺500 lira"),
        (TR, "Fiyat $20 dolara", "Fiyat $20 dolara"),
        # Three digits after the decimal separator may be thousands.
        (TR, "Fiyat 1,500 TL", "Fiyat 1,500 TL"),
        (TR, "Fiyat $1,500", "Fiyat $1,500"),
        (TR, "Fiyat 0,125 TL", "Fiyat sıfır Türk lirası on iki kuruş"),
        (TR, "$1,234 milyon", "bir virgül iki üç dört milyon dolar"),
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
        # "m" is minutes in a duration.
        (TR, "1h 30m", "bir saat otuz dakika"),
        (TR, "1h 30m'de", "bir saat otuz dakikada"),
        (TR, "5m 30s", "beş dakika otuz saniye"),
        (TR, "5m 30sn", "beş dakika otuz saniye"),
        (TR, "1sa 30m", "bir saat otuz dakika"),
        (TR, "1h 5m/sn", "1h beş metre saniye"),
        (TR, "5 km/sa", "beş kilometre saat"),
        (TR, "75 kW'tan", "yetmiş beş kilovattan"),
        (TR, "10 kWh'ten", "on kilovat saatten"),
        (TR, "120 m²", "yüz yirmi metrekare"),
        (TR, "5V", "beş volt"),
        (TR, "5 V", "beş volt"),
        (TR, "5G ağ, 5M kişi", "5G ağ, 5M kişi"),
        (TR, "3 GB'ye", "üç gigabayta"),
        (TR, "3 GB'nin", "üç gigabaytın"),
        (TR, "5 km'le", "beş kilometreyle"),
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
        (TR, "15.07.2026 TARİHİNDE", "on beş Temmuz iki bin yirmi altı TARİHİNDE"),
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
        (TR, "saat 09:05", "saat dokuz sıfır beş"),
        (TR, "Saat 9:00 ile 17:00 arası", "Saat dokuz ile on yedi arası"),
        # Without a cue it may not be a time.
        (TR, "Yuhanna 3:16'yı oku", "Yuhanna 3:16'yı oku"),
        (TR, "Oran 16:10", "Oran 16:10"),
        (TR, "Fiyat 3.45-4.20 arası", "Fiyat 3.45-4.20 arası"),
        (TR, "14.30 saatinde gelin", "on dört otuz saatinde gelin"),
        (TR, "Video 1:30 dakika", "Video 1:30 dakika"),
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
        (TR, "2. gün", "ikinci gün"),
        (TR, "3. haftasında", "üçüncü haftasında"),
        # A capitalized noun may start the next sentence.
        (TR, "3. Taksit ödenmedi", "üçüncü Taksit ödenmedi"),
        (TR, "Taksit sayısı 3. Taksit tutarı", "Taksit sayısı 3. Taksit tutarı"),
        (TR, "2026. yıl", "2026. yıl"),
        (TR, "245. sokak", "iki yüz kırk beşinci sokak"),
    ],
    "expand_abbreviations": [
        (TR, "KDV'den", "katma değer vergisinden"),
        (TR, "KDV'si", "katma değer vergisi"),
        (TR, "KDV'siz", "katma değer vergisiz"),
        (TR, "KDV'li", "katma değer vergili"),
        (TR, "IBAN'ınız", "ibanınız"),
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

# Sentences a bot commonly says: as written, by default, and with every option on.
EVERYDAY = [
    (
        "Toplam tutar 1.250,75 TL.",
        "Toplam tutar bin iki yüz elli Türk lirası yetmiş beş kuruş.",
        "Toplam tutar bin iki yüz elli Türk lirası yetmiş beş kuruş.",
    ),
    ("Fiyat 1,500 TL.", "Fiyat 1,500 TL.", "Fiyat 1,500 TL."),
    (
        "Hesabınızda 250 TL'niz var.",
        "Hesabınızda iki yüz elli Türk liranız var.",
        "Hesabınızda iki yüz elli Türk liranız var.",
    ),
    (
        "Bunun 25 TL'si kargo ücreti.",
        "Bunun yirmi beş Türk lirası kargo ücreti.",
        "Bunun yirmi beş Türk lirası kargo ücreti.",
    ),
    (
        "100 TL'ye kadar ücretsiz.",
        "yüz Türk lirasına kadar ücretsiz.",
        "yüz Türk lirasına kadar ücretsiz.",
    ),
    (
        "25 TL'yle ödeyebilirsiniz.",
        "yirmi beş Türk lirasıyla ödeyebilirsiniz.",
        "yirmi beş Türk lirasıyla ödeyebilirsiniz.",
    ),
    (
        "49,90 TL'ye alabilirsiniz.",
        "kırk dokuz Türk lirası doksan kuruşa alabilirsiniz.",
        "kırk dokuz Türk lirası doksan kuruşa alabilirsiniz.",
    ),
    (
        "Fiyat 25,50 TL'dir.",
        "Fiyat yirmi beş Türk lirası elli kuruştur.",
        "Fiyat yirmi beş Türk lirası elli kuruştur.",
    ),
    (
        "100 TL 3 taksit yapabiliriz.",
        "yüz Türk lirası 3 taksit yapabiliriz.",
        "yüz Türk lirası üç taksit yapabiliriz.",
    ),
    (
        "Fiyatlar:\n1. Kahve: 50 TL\n2. Çay: 20 TL",
        "Fiyatlar:\n1. Kahve: elli Türk lirası\n2. Çay: yirmi Türk lirası",
        "Fiyatlar:\nbir. Kahve: elli Türk lirası\niki. Çay: yirmi Türk lirası",
    ),
    (
        "Fiyat 10-20 TL arasında.",
        "Fiyat on ile yirmi Türk lirası arasında.",
        "Fiyat on ile yirmi Türk lirası arasında.",
    ),
    (
        "Bakiyeniz -15,20 TL.",
        "Bakiyeniz eksi on beş Türk lirası yirmi kuruş.",
        "Bakiyeniz eksi on beş Türk lirası yirmi kuruş.",
    ),
    ("Ürün 5 $'a satılıyor.", "Ürün beş dolara satılıyor.", "Ürün beş dolara satılıyor."),
    ("Kargo 10 €'yu geçmez.", "Kargo on avroyu geçmez.", "Kargo on avroyu geçmez."),
    ("KDV'si %20.", "K D V'si yüzde yirmi.", "katma değer vergisi yüzde yirmi."),
    (
        "KDV'siz fiyat 100 TL.",
        "K D V'siz fiyat yüz Türk lirası.",
        "katma değer vergisiz fiyat yüz Türk lirası.",
    ),
    (
        "%18 KDV dahildir.",
        "yüzde on sekiz K D V dahildir.",
        "yüzde on sekiz katma değer vergisi dahildir.",
    ),
    (
        "%50'ye varan indirim var.",
        "yüzde elliye varan indirim var.",
        "yüzde elliye varan indirim var.",
    ),
    ("Paketiniz 3 GB'ye kadar.", "Paketiniz üç gigabayta kadar.", "Paketiniz üç gigabayta kadar."),
    ("Paket 5 kg'ı geçmemeli.", "Paket beş kilogramı geçmemeli.", "Paket beş kilogramı geçmemeli."),
    ("5 V adaptör kullanın.", "beş volt adaptör kullanın.", "beş volt adaptör kullanın."),
    (
        "Hava bugün 25 °C.",
        "Hava bugün yirmi beş derece Santigrat.",
        "Hava bugün yirmi beş derece Santigrat.",
    ),
    ("Mağaza 5 km uzakta.", "Mağaza beş kilometre uzakta.", "Mağaza beş kilometre uzakta."),
    (
        "Uçuşunuz 1h 30m sürüyor.",
        "Uçuşunuz bir saat otuz dakika sürüyor.",
        "Uçuşunuz bir saat otuz dakika sürüyor.",
    ),
    (
        "Kargonuz 2-3 gün içinde gelir.",
        "Kargonuz 2-3 gün içinde gelir.",
        "Kargonuz iki ila üç gün içinde gelir.",
    ),
    ("Randevunuz saat 14:30'da.", "Randevunuz saat 14:30'da.", "Randevunuz saat on dört otuzda."),
    (
        "Mağaza 09:00-17:00 arası açık.",
        "Mağaza 09:00-17:00 arası açık.",
        "Mağaza dokuz ile on yedi arası açık.",
    ),
    (
        "Son ödeme tarihi 05.03.2026.",
        "Son ödeme tarihi beş Mart iki bin yirmi altı.",
        "Son ödeme tarihi beş Mart iki bin yirmi altı.",
    ),
    (
        "Garanti 2026'da bitiyor.",
        "Garanti 2026'da bitiyor.",
        "Garanti iki bin yirmi altıda bitiyor.",
    ),
    ("3. taksiti ödeyin.", "3. taksiti ödeyin.", "üçüncü taksiti ödeyin."),
    ("Ofis 4. katta.", "Ofis 4. katta.", "Ofis dördüncü katta."),
    ("Tedavinin 2. günü.", "Tedavinin 2. günü.", "Tedavinin ikinci günü."),
    ("2. haftada arayın.", "2. haftada arayın.", "ikinci haftada arayın."),
    ("3. Taksit ödenmedi.", "3. Taksit ödenmedi.", "üçüncü Taksit ödenmedi."),
    (
        "Taksit sayısı 3. Taksit tutarı 50 TL.",
        "Taksit sayısı 3. Taksit tutarı elli Türk lirası.",
        "Taksit sayısı üç. Taksit tutarı elli Türk lirası.",
    ),
    ("Müşteri numaranız 004512.", "Müşteri numaranız 004512.", "Müşteri numaranız 004512."),
    ("IBAN'ınızı söyleyin.", "I B A N'ınızı söyleyin.", "ibanınızı söyleyin."),
    (
        "ali@firma.com.tr adresine yazın.",
        "ali et firma nokta kom nokta te re adresine yazın.",
        "ali et firma nokta kom nokta te re adresine yazın.",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "language", "written", "spoken"), case_params(CASES))
async def test_case(transform, language, written, spoken):
    assert await TRANSFORMS[transform](written, "*", language) == spoken


@pytest.mark.asyncio
@pytest.mark.parametrize(("written", "by_default", "in_full"), EVERYDAY)
async def test_everyday_sentence(written, by_default, in_full):
    assert await DEFAULT_FORMATTER(written, "*", TR) == by_default
    assert await FULL_FORMATTER(written, "*", TR) == in_full


def test_every_category_turkish_writes_has_cases():
    assert Turkish.categories <= categories_with_cases(CASES)
