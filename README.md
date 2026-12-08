# STL2STEP

STL ya da 3MF dosyasını, üçgenleri analitik yüzeylerde (düzlem, silindir, koni, küre, torus) birleştirerek STEP'e çevirir.
Dönüşüm deterministiktir ve yapay zekâ kullanmaz; Python + OpenCascade (`cadquery-ocp`) ile çalışır.

*Converts STL and 3MF meshes to STEP by merging triangles into analytic faces (plane, cylinder, cone, sphere, torus)
within a tolerance. Deterministic, no AI required. Documentation is in Turkish.*

## Hızlı başlangıç (Windows)

1. Depoyu kısa yollu bir klasöre indirin (örneğin `C:\STL2STEP`).
2. `kur.bat` dosyasına çift tıklayın: Python 3.10+ bulur, `.venv` kurar, kütüphaneleri indirir.
3. `STL2STEP.bat` ile pencereyi açın ya da komut satırından:

```
stl2step-cli.bat parca.stl -o parca.step --tol 0.01
```

Ayarların tamamı, verilen güvenceler ve bilinen sınırlar: [BENIOKU.md](BENIOKU.md)

## Sınama

Bilinen yanıtlı sentetik parçalarla gerileme takımı:

```
.venv\Scripts\python.exe tests\regress.py . tests\out
.venv\Scripts\python.exe tests\threemf.py . tests\out
```

Gerçek modellerle kıyas (modeller depoda değildir; klasördeki her `*.stl` çevrilir ve yüz sayıları
`tests/bench_expected.json` ile karşılaştırılır):

```
.venv\Scripts\python.exe tests\bench.py C:\modellerim --jobs 4
```

## Durum

- CAD'den çıkmış mekanik parçalar için tasarlandı; organik/taranmış modellerde çoğu yüzey faset kalır.
- Karmaşık parçalarda kurulamayan eğri yüzler düz fasete düşer: sonuç doğrudur ama yüz sayısı artar.
- İdealleştirme (`--ideal`) isteğe bağlıdır; sonucu kötüleştiriyorsa kendini geri alır.
