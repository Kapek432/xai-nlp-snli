# HerBERT: Efficiently Pretrained Transformer-based Language Model for Polish

Mroczkowski, Rybak, Wróblewska, Gawlik (2021). [Publikacja](https://aclanthology.org/2021.bsnlp-1.1/).

## Zastosowanie w projekcie

Uzasadnienie planowanego transformera PL. Wybieramy bazowy checkpoint allegro/herbert-base-cased i osobny przyszły fine-tuning na obu zadaniach.

## Ograniczenia interpretacji

Bazowy model nie jest gotowym klasyfikatorem. HerBERT i DistilBERT różnią się architekturą i pretreningiem; nie izolujemy wpływu języka.

Notatka bibliograficzna z 19.10.2026; nie zastępuje pełnego audytu wszystkich tez publikacji.
