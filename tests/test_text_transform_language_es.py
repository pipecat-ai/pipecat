#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Spanish: what each transform should say, for a native speaker to review.

Each case is ``(language, written, spoken)``. Spain and part of Latin America write a
decimal comma ("1.234,5"); Mexico, Central America, the Caribbean, Peru and the
United States write a decimal point ("1,234.5").
"""

import pytest

from pipecat.transcriptions.language import Language
from pipecat.utils.text.transforms.languages import Spanish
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

CASES = {
    "expand_numbers": [
        # A number grouped with spaces is left whole, not read as two.
        (Language.ES, "Son 10 000 personas", "Son 10 000 personas"),
        (Language.ES, "Tengo 42 manzanas", "Tengo cuarenta y dos manzanas"),
        (Language.ES, "Son 1.234,5 kilos", "Son mil doscientos treinta y cuatro coma cinco kilos"),
        # Before "mil", "uno" shortens.
        (Language.ES, "Unos 21.000 habitantes", "Unos veintiún mil habitantes"),
        (Language.ES, "Hace -5 grados", "Hace menos cinco grados"),
        # A number that would agree with the noun after it is left as written.
        (Language.ES, "Hay 21 personas", "Hay 21 personas"),
        (Language.ES, "Hay 200 personas", "Hay 200 personas"),
        (Language.ES_MX, "Tome 1 tableta", "Tome 1 tableta"),
        (Language.ES, "Cuesta 1.500 euros", "Cuesta mil quinientos euros"),
        (Language.ES, "Cuesta 21 euros o 200 libras", "Cuesta 21 euros o 200 libras"),
        (Language.ES, "El 1 de mayo", "El uno de mayo"),
        (Language.ES, "Somos 21", "Somos veintiuno"),
        (Language.ES, "Son 1,5 litros", "Son uno coma cinco litros"),
        (Language.ES, "Solo ,5", "Solo cero coma cinco"),
        (Language.ES, "Versión 1.2.3", "Versión 1.2.3"),
        (Language.ES_AR, "Mide 3,5 metros", "Mide tres coma cinco metros"),
        (Language.ES_MX, "Mide 3.5 metros", "Mide tres punto cinco metros"),
        (Language.ES_US, "Son 1,000 personas", "Son mil personas"),
        # A number written in the other convention is left whole.
        (Language.ES, "Mide 3.5 metros", "Mide 3.5 metros"),
        (Language.ES_MX, "Mide 3,5 metros", "Mide 3,5 metros"),
        (Language.ES_MX, "Son 1.234,56 metros", "Son 1.234,56 metros"),
        # An amount that may be thousands is left whole; a number alone is a decimal.
        (Language.ES, "Son $1,500 y 1,500 €", "Son $1,500 y 1,500 €"),
        (Language.ES, "Pesa 1,500", "Pesa uno coma cinco cero cero"),
        # A date that isn't one is left whole.
        (Language.ES, "El 31/02/2026", "El 31/02/2026"),
    ],
    "expand_numbers(digit_cutoff=2025)": [
        (Language.ES, "Código 2030,5", "Código 2 0 3 0 coma 5"),
    ],
    "expand_percentages": [
        (Language.ES, "Sube un 12,5 %", "Sube un doce coma cinco por ciento"),
        (Language.ES, "Un 1.000 % más", "Un mil por ciento más"),
        (Language.ES, "Baja un -3 %", "Baja un menos tres por ciento"),
        (Language.ES, "Solo ,5 %", "Solo cero coma cinco por ciento"),
        (Language.ES, "De 5-10 %", "De 5 a diez por ciento"),
        (Language.ES, "En 2023 100 % de ellos", "En 2023 cien por ciento de ellos"),
        (Language.ES, "Un 21.000 %", "Un veintiún mil por ciento"),
        (Language.ES_AR, "Sube un 12,5 %", "Sube un doce coma cinco por ciento"),
        (Language.ES_MX, "Sube un 12.5 %", "Sube un doce punto cinco por ciento"),
        (Language.ES_US, "Sube un 3.5%", "Sube un tres punto cinco por ciento"),
        # A number written in the other convention is left whole.
        (Language.ES, "Sube un 12.5 %", "Sube un 12.5 %"),
        (Language.ES_MX, "Sube un 12,5 %", "Sube un 12,5 %"),
    ],
    "expand_percentages(read_trailing_zeros=True)": [
        (Language.ES, "Sube un 1,10 %", "Sube un uno coma uno cero por ciento"),
    ],
    "expand_currency": [
        (Language.ES, "2.50-3.50 €", "2.50 a 3.50 €"),
        (Language.ES, "Cuesta 500 US$", "Cuesta quinientos dólares"),
        (
            Language.ES,
            "Cuesta 1 234,50 €",
            "Cuesta mil doscientos treinta y cuatro euros con cincuenta céntimos",
        ),
        (Language.ES, "Son 10 000 €", "Son diez mil euros"),
        # A year can't start a number grouped with spaces.
        (Language.ES, "En 2023 500 € más", "En 2023 quinientos euros más"),
        (Language.ES, "Recaudó 2,5 millones €", "Recaudó dos coma cinco millones de euros"),
        (Language.ES, "Recaudó 1 millón €", "Recaudó un millón de euros"),
        # The symbol is written before or after the amount.
        (Language.ES, "Cuesta 42,50 €", "Cuesta cuarenta y dos euros con cincuenta céntimos"),
        (Language.ES, "Cuesta €42,50", "Cuesta cuarenta y dos euros con cincuenta céntimos"),
        (
            Language.ES,
            "Son 1.234,56 €",
            "Son mil doscientos treinta y cuatro euros con cincuenta y seis céntimos",
        ),
        # The number agrees with the currency's gender.
        (Language.ES, "Son 21 €", "Son veintiún euros"),
        (Language.ES, "Son 1 €", "Son un euro"),
        (Language.ES, "Son £21", "Son veintiuna libras"),
        (Language.ES, "Son £200", "Son doscientas libras"),
        # A round million takes "de" before the currency.
        (Language.ES, "Son 1.000.000 €", "Son un millón de euros"),
        (Language.ES, "Ganó $2,5 millones", "Ganó dos coma cinco millones de dólares"),
        (Language.ES, "Ganó $3 mil millones", "Ganó tres mil millones de dólares"),
        (Language.ES, "Ganó £200 mil", "Ganó doscientas mil libras"),
        (Language.ES, "Ganó $21 millones", "Ganó veintiún millones de dólares"),
        # An amount of one takes the singular scale, and "mil" alone.
        (Language.ES, "Ganó $1 mil millones", "Ganó mil millones de dólares"),
        (
            Language.ES,
            "Entre $1-2 millones",
            "Entre un millón de dólares a dos millones de dólares",
        ),
        (
            Language.ES,
            "Entre $1-3 mil millones",
            "Entre mil millones de dólares a tres mil millones de dólares",
        ),
        # Ranges and negative amounts.
        (Language.ES, "De $10-20", "De diez dólares a veinte dólares"),
        (Language.ES, "De 10-20 €", "De diez a veinte euros"),
        (Language.ES, "De 1-2 £", "De una a dos libras"),
        (Language.ES, "De 21-31 €", "De veintiuno a treinta y un euros"),
        (Language.ES, "Baja -5 €", "Baja menos cinco euros"),
        (Language.ES, "Baja de 5 € -2 €", "Baja de cinco euros menos dos euros"),
        (Language.ES, "De 5 €–10 €", "De cinco euros a diez euros"),
        # A symbol belongs to the amount before it, unless it touches the next number.
        (Language.ES, "Son 2€ 3 veces", "Son dos euros 3 veces"),
        (Language.ES, "El plan 1 $20", "El plan 1 veinte dólares"),
        (Language.ES, "Son $ 5", "Son cinco dólares"),
        (Language.ES, "Son US$5", "Son cinco dólares"),
        # "$" is the dollar in the United States, and the peso where the peso is
        # the currency.
        (Language.ES_US, "Cuesta $1,234", "Cuesta mil doscientos treinta y cuatro dólares"),
        (Language.ES_US, "Cuesta $2.99", "Cuesta dos dólares con noventa y nueve centavos"),
        (Language.ES_MX, "Cuesta $42.50", "Cuesta cuarenta y dos pesos con cincuenta centavos"),
        (Language.ES_MX, "Cuesta US$42.50", "Cuesta cuarenta y dos dólares con cincuenta centavos"),
        (Language.ES_AR, "Cuesta $42,50", "Cuesta cuarenta y dos pesos con cincuenta centavos"),
        # The currency's name after the amount isn't said twice.
        (Language.ES_MX, "Cuesta $500 pesos", "Cuesta quinientos pesos"),
        (Language.ES_MX, "Cuesta $1 peso", "Cuesta un peso"),
        (Language.ES_MX, "Son $5 millones de pesos", "Son cinco millones de pesos"),
        (Language.ES_MX, "Cuesta $20.50 pesos", "Cuesta veinte pesos con cincuenta centavos"),
        (Language.ES_MX, "Cuesta $500 MXN", "Cuesta quinientos pesos"),
        (Language.ES, "Cuesta 20 € euros", "Cuesta veinte euros"),
        # It says which currency a "$" is, in a range too.
        (Language.ES_MX, "Cuesta $20 dólares", "Cuesta veinte dólares"),
        (Language.ES_MX, "Cuesta $20 USD", "Cuesta veinte dólares"),
        (Language.ES, "Cuesta $20 pesos", "Cuesta veinte pesos"),
        (Language.ES_MX, "De $10-20 dólares", "De diez dólares a veinte dólares"),
        (Language.ES_MX, "De $10 a $20 USD", "De diez dólares a veinte dólares"),
        # The first "$" may be either currency.
        (Language.ES_MX, "Entre $10 y $20 dólares", "Entre $10 y veinte dólares"),
        (Language.ES_MX, "Entre $10 y $20 pesos", "Entre diez pesos y veinte pesos"),
        (Language.ES_MX, "Son 20 USD o USD 30", "Son veinte dólares o treinta dólares"),
        (Language.ES, "Cuesta $1,500 pesos", "Cuesta $1,500 pesos"),
        # An amount written in the other convention is left whole.
        (Language.ES, "Cuesta $42.50", "Cuesta $42.50"),
        (Language.ES_MX, "Son 42,50 €", "Son 42,50 €"),
        (Language.ES_MX, "Cuesta $42,50", "Cuesta $42,50"),
        (Language.ES_MX, "Son $2,5 millones", "Son $2,5 millones"),
        # Three digits after the decimal separator may be thousands.
        (Language.ES, "Cuesta $1,500", "Cuesta $1,500"),
        (Language.ES, "Cuesta 1,500 €", "Cuesta 1,500 €"),
        (Language.ES_MX, "Cuesta $1.500", "Cuesta $1.500"),
        (Language.ES, "Cuesta $0,005", "Cuesta cero coma cero cero cinco dólares"),
        (
            Language.ES,
            "Son $1,234 millones",
            "Son uno coma dos tres cuatro millones de dólares",
        ),
    ],
    "expand_units": [
        # A whole number agrees with the unit; a decimal is left as written.
        (Language.ES, "Solo 1 km", "Solo un kilómetro"),
        (Language.ES, "Corre 200 mi", "Corre doscientas millas"),
        (Language.ES, "Son 21 lb", "Son veintiuna libras"),
        (Language.ES, "Faltan 2,5 km", "Faltan 2,5 kilómetros"),
        (Language.ES, "Pesa 1,0 kg", "Pesa 1,0 kilogramos"),
        (Language.ES, "Usa 200 g de harina", "Usa doscientos gramos de harina"),
        (Language.ES, "Mide 1,75 m", "Mide 1,75 metros"),
        (Language.ES, "Bebe 2 l de agua", "Bebe dos litros de agua"),
        (Language.ES, "Mide 1.500 km", "Mide 1.500 kilómetros"),
        (Language.ES, "Hay 1.001 km", "Hay 1.001 kilómetros"),
        (Language.ES, "Hay 10 001 km", "Hay 10 001 kilómetros"),
        (Language.ES, "Distancia:\n1 mi", "Distancia:\nuna milla"),
        # A round million takes "de" before the unit.
        (Language.ES, "Son 1000000 km", "Son un millón de kilómetros"),
        (Language.ES, "Corre a 100 km/h", "Corre a cien kilómetros por hora"),
        (Language.ES, "Hace 1 °C", "Hace un grado Celsius"),
        (Language.ES, "Bajó a -5 °C", "Bajó a menos cinco grados Celsius"),
        # The first number of a range agrees with the unit after the second.
        (Language.ES, "Entre 5-10 km", "Entre cinco a diez kilómetros"),
        (Language.ES, "De 1-2 mi", "De una a dos millas"),
        # Followed by "a", not by its noun, a masculine number keeps its full form.
        (Language.ES, "De 1-2 km", "De uno a dos kilómetros"),
        (Language.ES, "De 21-31 mi", "De veintiuna a treinta y una millas"),
        # Thousands grouped with a space are left whole.
        (Language.ES, "Son 10 000 km", "Son 10 000 kilómetros"),
        (Language.ES, "En 2023 200 mi", "En 2023 doscientas millas"),
        # "mi" before a noun is "my".
        (Language.ES, "En 2020 mi padre se jubiló", "En 2020 mi padre se jubiló"),
        (Language.ES, "A las 5 mi hermano llega", "A las 5 mi hermano llega"),
        (Language.ES, "Está a 5 mi de aquí", "Está a cinco millas de aquí"),
        (Language.ES, "Son 5-10 mi al norte", "Son cinco a diez millas al norte"),
        (Language.ES_MX, "Faltan 2.5 km", "Faltan 2.5 kilómetros"),
    ],
    "email_to_speech": [
        (
            Language.ES_MX,
            "Escribe a ana_lopez-g+news@mi-empresa.com.mx",
            "Escribe a ana guion bajo lopez guion g más news arroba mi guion empresa punto com punto mx",
        ),
    ],
    "normalize_dates": [
        # A numeric date puts the day first.
        (Language.ES, "El 10/05/2023", "El diez de mayo de dos mil veintitrés"),
        (Language.ES, "El 2023-05-10", "El diez de mayo de dos mil veintitrés"),
        (
            Language.ES,
            "El 21-12-1999",
            "El veintiuno de diciembre de mil novecientos noventa y nueve",
        ),
        (Language.ES, "El 05/13/2023", "El 05/13/2023"),
        # Panama and Puerto Rico put the month first.
        (Language.ES_PA, "El 05/10/2023", "El diez de mayo de dos mil veintitrés"),
        (Language.ES_PR, "El 05/10/2023", "El diez de mayo de dos mil veintitrés"),
        # Spain says the first of the month "uno", Latin America "primero".
        (Language.ES, "El 01/01/2000", "El uno de enero de dos mil"),
        (Language.ES_MX, "El 01/01/2000", "El primero de enero de dos mil"),
        (Language.ES_AR, "El 01/01/2000", "El primero de enero de dos mil"),
    ],
    "normalize_times": [
        (Language.ES, "La llamada es a las 14:30", "La llamada es a las catorce y treinta"),
        (Language.ES, "Abre a la 1:00", "Abre a la una en punto"),
        # Without a cue it may not be a time.
        (Language.ES, "Lee Juan 3:16", "Lee Juan 3:16"),
        (Language.ES, "Dura 1:30 horas", "Dura 1:30 horas"),
        (Language.ES, "Sale a las 9:30 horas", "Sale a las nueve y treinta horas"),
        (Language.ES_MX, "Abre a las 9:00 a. m.", "Abre a las 9:00 a. m."),
        (Language.ES, "Abre de 9:00 a 17:30", "Abre de nueve en punto a diecisiete y treinta"),
        (Language.ES_MX, "Cierra a las 21:05", "Cierra a las veintiuna y cinco"),
        (Language.ES, "Abre de 9:00 - 17:30", "Abre de nueve en punto a diecisiete y treinta"),
    ],
    "expand_ordinals": [
        (Language.ES, "Vive en el 1.º piso", "Vive en el primer piso"),
        (Language.ES, "Vive en el 3.er piso", "Vive en el tercer piso"),
        (Language.ES_MX, "Vive en el 1er piso", "Vive en el primer piso"),
        (Language.ES, "Llegó 1.º", "Llegó primero"),
        # Shortened only before its noun.
        (Language.ES, "El 1.º de mayo", "El primero de mayo"),
        (Language.ES, "Quedó 3.º y ganó", "Quedó tercero y ganó"),
        (Language.ES, "Quedó 3.º ayer", "Quedó tercero ayer"),
        (Language.ES, "Vive en el 11.º piso", "Vive en el undécimo piso"),
        (Language.ES, "La 12.ª edición", "La duodécima edición"),
        (Language.ES, "El 111.º aniversario", "El centésimo undécimo aniversario"),
        (Language.ES, "Es la 3.ª vez", "Es la tercera vez"),
        (Language.ES, "La 21.ª edición", "La vigésima primera edición"),
    ],
    "VoiceFormatter(all)": [
        (Language.ES, "La 2.ª cita es a las 9:30", "La segunda cita es a las nueve y treinta"),
    ],
    "VoiceFormatter": [
        (
            Language.ES,
            "Un 15 % de $40 para ana@empresa.es",
            "Un quince por ciento de cuarenta dólares para ana arroba empresa punto es",
        ),
    ],
}

# Sentences a bot commonly says: as written, by default, and with every option on.
EVERYDAY = [
    (
        "El total es 42,50 €.",
        "El total es cuarenta y dos euros con cincuenta céntimos.",
        "El total es cuarenta y dos euros con cincuenta céntimos.",
    ),
    (
        "El café cuesta 2 € y el té 3 €.",
        "El café cuesta dos euros y el té tres euros.",
        "El café cuesta dos euros y el té tres euros.",
    ),
    (
        "El plan cuesta 10 € al mes durante 12 meses.",
        "El plan cuesta diez euros al mes durante 12 meses.",
        "El plan cuesta diez euros al mes durante doce meses.",
    ),
    ("Son 12 € 3 meses.", "Son doce euros 3 meses.", "Son doce euros tres meses."),
    ("Son 100 US$ 3 meses.", "Son cien dólares 3 meses.", "Son cien dólares tres meses."),
    (
        "Cuesta entre 10-20 €.",
        "Cuesta entre diez a veinte euros.",
        "Cuesta entre diez a veinte euros.",
    ),
    (
        "Cuesta 10€-20€ por persona.",
        "Cuesta diez euros a veinte euros por persona.",
        "Cuesta diez euros a veinte euros por persona.",
    ),
    (
        "Cuesta 10 € - 20 € por persona.",
        "Cuesta diez euros a veinte euros por persona.",
        "Cuesta diez euros a veinte euros por persona.",
    ),
    (
        "Los precios son:\n1. Café: 2 €\n2. Té: 3 €\n3. Zumo: 4 €",
        "Los precios son:\n1. Café: dos euros\n2. Té: tres euros\n3. Zumo: cuatro euros",
        "Los precios son:\nuno. Café: dos euros\ndos. Té: tres euros\ntres. Zumo: cuatro euros",
    ),
    (
        "Total: 12 €\n2 cafés y 1 té",
        "Total: doce euros\n2 cafés y 1 té",
        "Total: doce euros\ndos cafés y 1 té",
    ),
    (
        "Tu saldo es de -15,20 €.",
        "Tu saldo es de menos quince euros con veinte céntimos.",
        "Tu saldo es de menos quince euros con veinte céntimos.",
    ),
    (
        "La casa cuesta 250.000 €.",
        "La casa cuesta doscientos cincuenta mil euros.",
        "La casa cuesta doscientos cincuenta mil euros.",
    ),
    (
        "Ganó 2 millones €\n3 veces.",
        "Ganó dos millones de euros\n3 veces.",
        "Ganó dos millones de euros\ntres veces.",
    ),
    (
        "Hace 25 °C y faltan 10 km.",
        "Hace veinticinco grados Celsius y faltan diez kilómetros.",
        "Hace veinticinco grados Celsius y faltan diez kilómetros.",
    ),
    (
        "Tienes un 20 % de descuento.",
        "Tienes un veinte por ciento de descuento.",
        "Tienes un veinte por ciento de descuento.",
    ),
    (
        "Su cita es el 15/07/2026 a las 9:30.",
        "Su cita es el quince de julio de dos mil veintiséis a las 9:30.",
        "Su cita es el quince de julio de dos mil veintiséis a las nueve y treinta.",
    ),
    ("Es la 2.ª vez que llama.", "Es la 2.ª vez que llama.", "Es la segunda vez que llama."),
    ("Cuesta $1,500.", "Cuesta $1,500.", "Cuesta $1,500."),
    ("Cuesta US$1,500.", "Cuesta US$1,500.", "Cuesta US$1,500."),
    ("Cuesta 1,500 USD.", "Cuesta 1,500 USD.", "Cuesta 1,500 USD."),
    (
        "Cuesta entre $10 y $20 pesos.",
        "Cuesta entre $10 y veinte pesos.",
        "Cuesta entre $10 y veinte pesos.",
    ),
    ("Pesa 3.5 kg.", "Pesa 3.5 kilogramos.", "Pesa 3.5 kilogramos."),
    ("Su código es 004512.", "Su código es 004512.", "Su código es 004512."),
]


# What Spanish does in each situation text is easy to misread in, with every option on.
READINGS: Readings = {
    "one before a noun": [
        Gap(
            Language.ES,
            "Tiene 1 mensaje.",
            "Tiene un mensaje.",
            "A number doesn't agree with a noun the transform doesn't know",
        ),
        Gap(
            Language.ES,
            "Tiene 1 nueva cita.",
            "Tiene una nueva cita.",
            "A number doesn't agree with a noun the transform doesn't know",
        ),
    ],
    "number ends a sentence": [
        (Language.ES, "Pedí 3. ¿Es correcto?", "Pedí tres. ¿Es correcto?"),
    ],
    "opening hours": [
        Gap(
            Language.ES,
            "Abrimos de 8-10 h.",
            "Abrimos de ocho a diez horas.",
            "A range of plain numbers is read only before a counted noun",
        ),
        Gap(
            Language.ES,
            "Abrimos de 9-17.",
            "Abrimos de nueve a diecisiete.",
            "A range of plain numbers is read only before a counted noun",
        ),
    ],
    "counted range": [
        Gap(
            Language.ES,
            "Tarda 2-3 días.",
            "Tarda de dos a tres días.",
            "Spanish lists no nouns a range of plain numbers counts",
        ),
    ],
    "phone number": [
        (Language.ES, "Llame al 612 345 678.", "Llame al 612 345 678."),
        (Language.ES, "Llame al +34 612 345 678.", "Llame al +34 612 345 678."),
    ],
    "day and month name": [
        (Language.ES, "Es el 10 de mayo.", "Es el diez de mayo."),
        (
            Language.ES,
            "Es el 10 de mayo de 2025.",
            "Es el diez de mayo de dos mil veinticinco.",
        ),
    ],
    "year": [
        (Language.ES, "Abrió en 1985.", "Abrió en mil novecientos ochenta y cinco."),
        (Language.ES, "Abrió en 2019.", "Abrió en dos mil diecinueve."),
    ],
    "grouped number": [
        Gap(
            Language.ES,
            "Son 1.234 personas.",
            "Son mil doscientas treinta y cuatro personas.",
            "A number doesn't agree with a noun the transform doesn't know",
        ),
        Gap(
            Language.ES_MX,
            "Son 1,234 personas.",
            "Son mil doscientas treinta y cuatro personas.",
            "A number doesn't agree with a noun the transform doesn't know",
        ),
        (Language.ES, "Son 1.234 en total.", "Son mil doscientos treinta y cuatro en total."),
    ],
    "one percent": [
        (Language.ES, "Sube un 1 %.", "Sube un uno por ciento."),
    ],
    "percent range": [
        (Language.ES, "Ahorre un 5-10 %.", "Ahorre un cinco a diez por ciento."),
    ],
    "one of a currency": [
        (Language.ES, "Cuesta 1 €.", "Cuesta un euro."),
        (Language.ES, "Es suyo por £1.", "Es suyo por una libra."),
    ],
    "local currency": [
        (Language.ES_ES, "Cuesta 12,50 €.", "Cuesta doce euros con cincuenta céntimos."),
        (Language.ES_MX, "Cuesta $12.50.", "Cuesta doce pesos con cincuenta centavos."),
        (Language.ES_AR, "Cuesta $12,50.", "Cuesta doce pesos con cincuenta centavos."),
        (Language.ES_US, "Cuesta $12.50.", "Cuesta doce dólares con cincuenta centavos."),
    ],
    "large amount": [
        (
            Language.ES,
            "Recaudó 2,5 millones €.",
            "Recaudó dos coma cinco millones de euros.",
        ),
        (Language.ES, "Recaudó £200 mil.", "Recaudó doscientas mil libras."),
        Gap(
            Language.ES,
            "Recaudó 2,5 M€.",
            "Recaudó dos coma cinco millones de euros.",
            "Spanish lists no abbreviations of its scale words",
        ),
    ],
    "one of a unit": [
        (Language.ES, "Gire después de 1 km.", "Gire después de un kilómetro."),
        (Language.ES, "Está a 1 mi.", "Está a una milla."),
    ],
    "decimal unit": [
        (Language.ES, "Está a 2,5 km.", "Está a dos coma cinco kilómetros."),
    ],
    "unit range": [
        (Language.ES, "Mide 1-2 km.", "Mide uno a dos kilómetros."),
    ],
    "date in a sentence": [
        (Language.ES, "Vence el 10/05/2025.", "Vence el diez de mayo de dos mil veinticinco."),
        (
            Language.ES,
            "Desde el 10/05/2025.",
            "Desde el diez de mayo de dos mil veinticinco.",
        ),
    ],
    "date without a year": [
        Gap(
            Language.ES,
            "Vence el 05/10.",
            "Vence el 05/10.",
            'expand_numbers reads half of it ("05/diez")',
        ),
    ],
    "time in a sentence": [
        (Language.ES, "Es a las 9:05.", "Es a las nueve y cinco."),
        Gap(
            Language.ES,
            "Es a las 9:05 h.",
            "Es a las nueve y cinco.",
            'Spanish doesn\'t read "h" as part of a time',
        ),
    ],
    "ordinal in a sentence": [
        (Language.ES, "En el 3.º piso.", "En el tercer piso."),
        (Language.ES, "En la 3.ª gran puerta.", "En la tercera gran puerta."),
    ],
    "ordinal mark ends a sentence": [
        (Language.ES, "Llegué 3.º. ¿Lo comprueba?", "Llegué tercero. ¿Lo comprueba?"),
    ],
}


@pytest.mark.asyncio
@pytest.mark.parametrize(("transform", "language", "written", "spoken"), case_params(CASES))
async def test_case(transform, language, written, spoken):
    assert await TRANSFORMS[transform](written, "*", language) == spoken


@pytest.mark.asyncio
@pytest.mark.parametrize(("written", "by_default", "in_full"), EVERYDAY)
async def test_everyday_sentence(written, by_default, in_full):
    assert await DEFAULT_FORMATTER(written, "*", Language.ES) == by_default
    assert await FULL_FORMATTER(written, "*", Language.ES) == in_full


@pytest.mark.asyncio
@pytest.mark.parametrize(("language", "written", "spoken"), reading_params(READINGS))
async def test_reading(language, written, spoken):
    assert await FULL_FORMATTER(written, "*", language) == spoken


def test_every_category_spanish_writes_has_cases():
    assert Spanish.categories <= categories_with_cases(CASES)
