# CDSC-E: audyt kierunku pary

Data: 2026-10-19. Źródło: `allegro/klej-cdsc-e`, rewizja `3baec930b2f10cc837af55dcbbeab240c6643ad2`, wyłącznie split treningowy.

Decyzja: **przesłanka = sentence_B, hipoteza = sentence_A**. Kanoniczne etykiety: entailment=0, neutral=1, contradiction=2.

Uzasadnienie: publikacja [Wróblewska i Krasnowska-Kieraś, 2017, s. 788](https://aclanthology.org/P17-1073.pdf) definiuje wynikanie jako „b entails a”. Sprawdzono pierwsze 25 par treningowych oznaczonych ENTAILMENT oraz pierwsze 25 takich par z długością B większą niż 1,7 długości A. Wiele pierwszych przykładów to parafrazy i nie rozstrzyga kierunku; pary asymetryczne pozwalają go ustalić.

Pary wskazujące B -> A (źródłowe `pair_ID`, wszystkie w train):

- 49 — szczegółowy opis łodzi motorowej implikuje płynięcie łodzią.
- 108 — opis ubrania i skoku z kamienia implikuje skok chłopca z głazu.
- 158 — szczegółowy opis skoku implikuje, że chłopiec zeskakuje.
- 185 — osoba klęcząca na lodowisku jest osobą klęczącą.
- 267 — mężczyźni w strojach kąpielowych wskakujący do wody spełniają ogólniejszy opis skoku.
- 329 — szczegółowy opis niebieskiego owada implikuje lot owada.
- 357 — podparcie snowboardzisty jedną ręką na śniegu implikuje podparcie ręką.
- 368 — szczegółowy opis osła, wozu i mężczyzny implikuje człowieka siedzącego w wozie zaprzężonym w osła.
- 369 — szczegółowy opis dziewczynki i aparatu implikuje patrzenie przez obiektyw.
- 381 — lot helikoptera i samolotu nad budynkami implikuje lot obu maszyn.
- 394 — obserwowanie piłki lecącej do bramki implikuje patrzenie w kierunku piłki.
- 401 — szczegółowy opis zjazdu po poręczy implikuje zjazd na snowboardzie.
- 488 — szczegółowy opis kobiety, psa i dziewczynki na monocyklu implikuje ogólniejszy opis wspólnego poruszania się.
- 535 — mały chłopiec pchający wózek sklepowy jest chłopcem pchającym wózek.
- 542 — para idąca przez kościół implikuje idących mężczyznę i kobietę.
- 566 — mężczyzna przemieszczający się z psim zaprzęgiem spełnia ogólne „mężczyzna jedzie”.
- 618 — szczegółowy opis osób stojących i siedzącego mężczyzny implikuje ogólniejszy opis tych pozycji.
- 672 — szczegółowy opis wędkarzy implikuje stojących chłopaka i mężczyznę.
- 676 — kilka skaczących osób implikuje istnienie osoby skaczącej.
- 689 — kobieta opalająca się na leżaku jest kobietą opalającą się.
- 726 — mężczyzna biegnący z kulą do kręgli jest mężczyzną biegnącym.

To audyt kierunku, nie nowa anotacja jakości całego korpusu. Przykłady 123 i 152 z pierwszej grupy oraz 469 i 636 z drugiej mają różnice szczegółów, których nie traktujemy jako jednoznacznego dowodu kierunku. Nie poprawiamy ich etykiet ani nie usuwamy ich z oficjalnego benchmarku. Nie używano testu do wyboru konfiguracji modelu.

Lokalne listy sprawdzanych par: `data/raw/cdsc_direction_audit.json` i `data/raw/cdsc_direction_asymmetric.json` (poza Git). Powtórzenie audytu wymaga tej samej rewizji i powyższych reguł wyboru. Sam parametr `--premise-column sentence_B` jest nadal wymagany przez CLI i zapisywany w summary.
