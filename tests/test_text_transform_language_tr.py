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
    Gap,
    Readings,
    case_params,
    categories_with_cases,
    reading_params,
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

# What Turkish does in each situation text is easy to misread in, with every option on.
READINGS: Readings = {
    "one before a noun": [
        (TR, "Sepetinizde 1 ürün var.", "Sepetinizde bir ürün var."),
        (TR, "Bugün 1 yeni mesajınız var.", "Bugün bir yeni mesajınız var."),
    ],
    "number ends a sentence": [
        (
            TR,
            "Sepetinizdeki ürün sayısı 3. Onaylıyor musunuz?",
            "Sepetinizdeki ürün sayısı üç. Onaylıyor musunuz?",
        ),
        (TR, "Toplam kişi sayısı 12. Doğru mu?", "Toplam kişi sayısı on iki. Doğru mu?"),
    ],
    "opening hours": [
        Gap(
            TR,
            "Mağazamız her gün 9-18 arasında açık.",
            "Mağazamız her gün dokuz ile on sekiz arasında açık.",
            "A range of plain numbers is read only before a few nouns, and hours have none",
        ),
        Gap(
            TR,
            "Hafta içi saat 10-19 arasında hizmet veriyoruz.",
            "Hafta içi saat on ile on dokuz arasında hizmet veriyoruz.",
            "A range of plain numbers is read only before a few nouns, and hours have none",
        ),
    ],
    "counted range": [
        (
            TR,
            "Siparişiniz 2-3 gün içinde teslim edilir.",
            "Siparişiniz iki ila üç gün içinde teslim edilir.",
        ),
        Gap(
            TR,
            "İade işlemi 5-10 iş günü sürer.",
            "İade işlemi beş ila on iş günü sürer.",
            'A range of plain numbers is read only right before a few nouns, and "iş" isn\'t one',
        ),
    ],
    "phone number": [
        Gap(
            TR,
            "Bizi 0212 555 01 32 numarasından arayabilirsiniz.",
            "Bizi sıfır iki yüz on iki beş yüz elli beş sıfır bir otuz iki numarasından arayabilirsiniz.",
            "No transform reads phone numbers",
        ),
        Gap(
            TR,
            "Kayıtlı numaranız +90 532 123 45 67.",
            "Kayıtlı numaranız artı doksan beş yüz otuz iki yüz yirmi üç kırk beş altmış yedi.",
            "No transform reads phone numbers",
        ),
    ],
    "day and month name": [
        (TR, "Randevunuz 10 Mayıs Cumartesi günü.", "Randevunuz on Mayıs Cumartesi günü."),
        (TR, "Kampanya 1 Haziran'da başlıyor.", "Kampanya bir Haziran'da başlıyor."),
        (TR, "Teklif 15 Mart'a kadar geçerli.", "Teklif on beş Mart'a kadar geçerli."),
    ],
    "year": [
        (
            TR,
            "Şirketimiz 1985 yılında kuruldu.",
            "Şirketimiz bin dokuz yüz seksen beş yılında kuruldu.",
        ),
        (TR, "Bu şubemiz 2019'da açıldı.", "Bu şubemiz iki bin on dokuzda açıldı."),
    ],
    "grouped number": [
        (TR, "Salon 1.250 kişi alıyor.", "Salon bin iki yüz elli kişi alıyor."),
        (TR, "Hesabınızda 12.500 puan var.", "Hesabınızda on iki bin beş yüz puan var."),
    ],
    "one percent": [
        (TR, "Komisyon oranı %1.", "Komisyon oranı yüzde bir."),
        (TR, "Bu işlemden %1 komisyon alıyoruz.", "Bu işlemden yüzde bir komisyon alıyoruz."),
        (TR, "Fiyatlar %1'den fazla arttı.", "Fiyatlar yüzde birden fazla arttı."),
    ],
    "percent range": [
        (
            TR,
            "Seçili ürünlerde %10-20 indirim var.",
            "Seçili ürünlerde yüzde on ila yirmi indirim var.",
        ),
        (
            TR,
            "İndirimler %20-50 arasında değişiyor.",
            "İndirimler yüzde yirmi ile elli arasında değişiyor.",
        ),
    ],
    "one of a currency": [
        (TR, "Kargo ücreti sadece 1 TL.", "Kargo ücreti sadece bir Türk lirası."),
        (
            TR,
            "İkinci ürünü 1 TL'ye alabilirsiniz.",
            "İkinci ürünü bir Türk lirasına alabilirsiniz.",
        ),
        (TR, "Kartınızdan 1 € çekildi.", "Kartınızdan bir avro çekildi."),
    ],
    "local currency": [
        (TR, "Toplam tutar 149,90 TL.", "Toplam tutar yüz kırk dokuz Türk lirası doksan kuruş."),
        (TR, "Aylık ücret ₺250.", "Aylık ücret iki yüz elli Türk lirası."),
        (TR, "Bakiyeniz 1.250,50 TRY.", "Bakiyeniz bin iki yüz elli Türk lirası elli kuruş."),
    ],
    "large amount": [
        (TR, "Evin fiyatı 2,5 milyon TL.", "Evin fiyatı iki virgül beş milyon Türk lirası."),
        Gap(
            TR,
            "Projenin bütçesi 3 mn TL.",
            "Projenin bütçesi üç milyon Türk lirası.",
            '"mn" isn\'t one of the scale words',
        ),
    ],
    "one of a unit": [
        (TR, "Paketin ağırlığı 1 kg.", "Paketin ağırlığı bir kilogram."),
        (TR, "Otel, 1 km sonra sağda.", "Otel, bir kilometre sonra sağda."),
        (
            TR,
            "Ağırlığı 1 kg'a kadar olan paketler ücretsiz.",
            "Ağırlığı bir kilograma kadar olan paketler ücretsiz.",
        ),
    ],
    "decimal unit": [
        (TR, "Mağaza buradan 2,5 km uzakta.", "Mağaza buradan iki virgül beş kilometre uzakta."),
        (TR, "Paketiniz 1,8 kg geliyor.", "Paketiniz bir virgül sekiz kilogram geliyor."),
    ],
    "unit range": [
        (TR, "Otel, metroya 1-2 km uzakta.", "Otel, metroya bir ila iki kilometre uzakta."),
        (TR, "Paketler 1-5 kg arasında olmalı.", "Paketler bir ile beş kilogram arasında olmalı."),
    ],
    "date in a sentence": [
        (
            TR,
            "Siparişiniz 15.03.2025 tarihinde teslim edildi.",
            "Siparişiniz on beş Mart iki bin yirmi beş tarihinde teslim edildi.",
        ),
        (
            TR,
            "Faturanızı 05.10.2025'e kadar ödeyebilirsiniz.",
            "Faturanızı beş Ekim iki bin yirmi beşe kadar ödeyebilirsiniz.",
        ),
    ],
    "date without a year": [
        Gap(
            TR,
            "Randevunuz 15.03 tarihinde.",
            "Randevunuz on beş Mart tarihinde.",
            "A date is read only with its year",
        ),
        Gap(
            TR,
            "Kargonuz 05/10 tarihinde yola çıktı.",
            "Kargonuz beş Ekim tarihinde yola çıktı.",
            "A date is read only with its year",
        ),
    ],
    "time in a sentence": [
        (TR, "Randevunuz saat 14:00'te.", "Randevunuz saat on dörtte."),
        (TR, "Otobüs saat 09:05'te kalkıyor.", "Otobüs saat dokuz sıfır beşte kalkıyor."),
        (TR, "Görüşmeniz yarın 14.30'da.", "Görüşmeniz yarın on dört otuzda."),
    ],
    "ordinal in a sentence": [
        (TR, "Ofisimiz 3. katta.", "Ofisimiz üçüncü katta."),
        Gap(
            TR,
            "Bu sizin 2. siparişiniz.",
            "Bu sizin ikinci siparişiniz.",
            'An ordinal is read only before the nouns it is known with, and "sipariş" isn\'t one',
        ),
        Gap(
            TR,
            "Denemenin 7. gününden sonra ücret alınır.",
            "Denemenin yedinci gününden sonra ücret alınır.",
            "The noun's ending \"-ünden\" isn't among those an ordinal is known with",
        ),
    ],
    "ordinal mark ends a sentence": [
        (
            TR,
            "Şu anda sırada 3'üncüsünüz. Beklemek ister misiniz?",
            "Şu anda sırada üçüncüsünüz. Beklemek ister misiniz?",
        ),
        (TR, "Yarışmada takımınız 2'nci. Tebrikler!", "Yarışmada takımınız ikinci. Tebrikler!"),
    ],
}


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "language", "written", "spoken"), case_params(CASES))
async def test_case(transform, language, written, spoken):
    assert await TRANSFORMS[transform](written, "*", language) == spoken


@pytest.mark.asyncio
@pytest.mark.parametrize(("written", "by_default", "in_full"), EVERYDAY)
async def test_everyday_sentence(written, by_default, in_full):
    assert await DEFAULT_FORMATTER(written, "*", TR) == by_default
    assert await FULL_FORMATTER(written, "*", TR) == in_full


@pytest.mark.asyncio
@pytest.mark.parametrize(("language", "written", "spoken"), reading_params(READINGS))
async def test_reading(language, written, spoken):
    assert await FULL_FORMATTER(written, "*", language) == spoken


def test_every_category_turkish_writes_has_cases():
    assert Turkish.categories <= categories_with_cases(CASES)
