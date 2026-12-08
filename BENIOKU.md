# STL2STEP

STL ya da 3MF dosyasını, üçgenleri analitik yüzeylerde (düzlem, silindir, koni, küre, torus) birleştirerek STEP'e çevirir.
Dönüşüm yapay zekâ kullanmaz; aynı girdi her zaman aynı çıktıyı verir. İnternet gerektirmez (kurulum hariç).

## Kurulum (bir kez)

1. Bu klasörü kalıcı ve **kısa yollu** bir yere koyun (örneğin `C:\STL2STEP`). Yol 90 karakteri aşarsa
   Windows'un 260 karakter sınırı yüzünden OpenCascade kütüphaneleri yüklenemez; `kur.bat` bu durumda uyarır.
2. `kur.bat` dosyasına çift tıklayın.
   - Sistemde Python 3.10+ varsa onu kullanır; yoksa winget ile kurmayı önerir.
   - Bu klasörün içine `.venv` adlı ayrı bir ortam kurar, sistemdeki Python paketlerine dokunmaz.
   - numpy ve OpenCascade (`cadquery-ocp`) paketlerini indirir (diskte yaklaşık 600 MB).

## Kullanım

- **Pencere:** `STL2STEP.bat` dosyasına çift tıklayın ya da bir STL / 3MF dosyasını üzerine sürükleyip bırakın.
- **Komut satırı:** `stl2step-cli.bat parca.stl -o parca.step --tol 0.01 --gap 0.05`
- Aynı anda birden fazla kopya çalıştırılabilir; her dönüşüm ayrı bir işlemdir.
- **3MF:** yapı listesindeki nesneler yerleşimleri ve birimleriyle okunur; her nesne ayrı gövde olur (birbirine değen
  nesneler birleştirme ayarına göre kaynaşır). Renk ve malzeme aktarılmaz. Dilimleyici proje dosyalarındaki (Bambu Studio,
  OrcaSlicer, PrusaSlicer) değiştirici, negatif hacim ve destek yardımcıları ile destek nesneleri atlanır; kaç tanesinin
  atlandığı günlükte yazar.

### Temel ayarlar (v1)

| Ayar | Anlamı | Varsayılan |
|---|---|---|
| Tolerans (`--tol`) | STL köşe noktalarının oturtulan yüzeye izin verilen en büyük uzaklığı (mm). Büyüdükçe daha çok yüzey birleşir. | 0.01 |
| Gövdeleri birleştir (`--no-merge` ile kapanır) | Her gövde önce kendi başına katıya çevrilir, sonra temas eden veya iç içe geçen katılar OpenCascade ile tek katıda birleştirilir. Kapalıyken STEP'te ayrı katılar kalır. | açık |
| Boşluk toleransı (`--gap`) | İki ayrı gövdenin karşılıklı duran düz yüzleri bu mesafeden yakınsa ortak bir düzleme alınır; böylece arada kıl payı boşluk kalan parçalar da birleşir. Yüzler en çok bu değerin yarısı kadar kayar. | 0 |
| Eğri yüzey açı sınırı (`--angle`) | Komşu fasetler arasındaki açı bundan küçükse aynı eğri yüzeyin parçası sayılır. Çok kaba (az kenarlı) silindirler için artırın. | 32° |
| Sehim sınırı (`--sag`) | Oturtulan yüzey ile düz üçgenlerin kendisi arasındaki en büyük fark (mm). Bilerek fasetli tasarlanmış yüzeylerin eğriye çevrilmesini önler. 0 = otomatik (parça boyutunun %0,2'si). | 0 (otomatik) |
| Süre sınırı (`--max-seconds`) | Gövde başına eğri yüzey arama süresi. Dolarsa bakılamayan bölgeler düz faset kalır (yalnızca gerçekten eşdüzlem olanlar birleştirilir) ve yüz sayısı belirgin artar; günlükte "sure siniri doldu" yazar. Bu durumda değeri artırıp yeniden çevirin. | 600 |

### İdealleştirme (v2, isteğe bağlı)

`--ideal` (pencerede "İdealleştir") açıldığında araç, tanıdığı yüzeyler arasındaki **neredeyse** ilişkileri **tam** hale getirir:

- eksenlerden çok az sapmış parça (birbirine değen gövdelerin tamamı) tek parça halinde, biçimi değişmeden X/Y/Z'ye döndürülür,
- neredeyse paralel/dik yüzler ve eksenler hizalanır (X/Y/Z eksenlerine ya da birbirlerine),
- neredeyse aynı düzlemdeki yüzler tek düzleme toplanır,
- neredeyse eş merkezli silindir/koni/toruslar aynı eksene alınır,
- neredeyse eşit yarıçaplar eşitlenir; uygunsa yuvarlak değere çekilir (`--no-round` ile kapanır),
- bu işlemlerden sonra tolerans altına düşen küçük basamak ve yüzler komşusuna katılır,
- aynı yüzeye düşen komşu yüzler birleştirilir.

| Ayar | Anlamı | Varsayılan |
|---|---|---|
| Açı sınırı (`--ideal-angle`) | Bu açıdan küçük yön farkları "aynı yön" sayılır. | 0.5° |
| En büyük kayma (`--ideal-dist`) | Hiçbir yüzün hiçbir köşesi bundan fazla kaymaz. Aşan değişiklik uygulanmaz. | 0.05 mm |

Her değişiklik günlüğe numarasıyla yazılır ve STEP'in yanına `...step.rapor.json` olarak kaydedilir
(kural, fark miktarı, en büyük kayma, uygulandı/reddedildi/geri alındı).

İdealleştirme sonucu **asla kötüleştirmez**; bunun için üç güvence vardır:

- Komşusuna teğet geçen yüzler (radyüsler ve bağlandıkları yüzler) tek başına yalnızca tolerans kadar oynatılır.
  Teğet birleşimde yüzeylerden biri yüzde birkaç milimetre kaysa ortak kenar bozulur; o yüzden bu yüzlerde
  kural "teğet komşusu var" diye reddedilir.
- Bir yüz, düzeltilmiş yüzeyiyle kurulamazsa değişiklik o yüzde ve köşe komşularında geri alınır, yüz eski haliyle kurulur.
- Dönüşüm her zaman iki kez kurulur: bir kez düzeltilmiş yüzeylerle, bir kez kuralsız (hizalama ve temas yüzleri
  ikisinde de vardır). İdealleştirilmiş katı yalnızca her ölçüde en az kuralsız olan kadar iyiyse (güvenilir gövde,
  başarılı birleştirme, katı ve yüz sayısı) **ve** iki katının yüzeyleri birbirinden en çok
  `2 × en büyük kayma + 2 × tolerans` kadar ayrıksa yazılır. Aksi halde kuralsız sonuç yazılır ve rapora
  kuralların neden geri alındığı işlenir. Bu yüzden idealleştirme açıkken katı kurma süresi yaklaşık iki katına çıkar.

Parça eksenlere döndürüldüyse STEP, STL'e göre o kadar (raporda yazan mesafe kadar) kaymış olur.

### AI'a danışma (isteğe bağlı)

Kural motoru sınırdaki değişikliklerde temkinli davranır. İsterseniz bu **kararsız** noktalar bir AI servisine sorulur
(`--ai`, pencerede "Kararsız noktaları AI'a sor"). Dönüşümün kendisi AI kullanmaz; AI yalnızca "bu fark tasarım gereği mi,
dışa aktarım hatası mı" sorusuna evet/hayır der.

- Ayarlar: pencerede **AI ayarları...** (servis, adres, model, API anahtarı). Üç tür servis desteklenir:
  - **OpenAI biçimi:** DeepSeek, OpenAI, Mistral, OpenRouter ve yerel Ollama ön ayarlı; bu biçimi konuşan her servis
    için özel adres girilebilir (yerel adreslerde anahtar gerekmez).
  - **Claude (Anthropic):** kendi SDK'sı ile. Bir kez `.venv\Scripts\python.exe -m pip install anthropic` gerekir.
    Anahtar boş bırakılırsa `ANTHROPIC_API_KEY` ortam değişkeni ya da `ant auth login` oturumu kullanılır.
  - **Google Gemini:** kendi `generateContent` arayüzü ile; ek paket gerekmez.
- Ön ayarlardaki model adları ucuz/hızlı modellerdir ve zamanla değişir; gerekirse elle düzeltin.
- Anahtar bu bilgisayarda düz metin olarak `%APPDATA%\STL2STEP\ai.json` içinde saklanır.
  İsterseniz dosyaya yazmak yerine `STL2STEP_AI_KEY` ortam değişkenini kullanın.
- Servise yalnızca kararsız değişikliklerin kısa bir özeti gider (kural, fark, kayma, parça boyutu): birkaç yüz token.
  Mesh, geometri veya dosya adı gönderilmez.
- AI'ın kabulü bile bir yüzü "en büyük kayma"nın 3 katından fazla oynatamaz. Yanıt alınamazsa varsayılan kurallar geçerlidir.

## Ne garanti edilir

- Her STL köşe noktası, ait olduğu STEP yüzeyine en fazla **tolerans** kadar uzaktır (idealleştirme açıksa en fazla
  "en büyük kayma" kadar). Rapordaki "en büyük sapma" bunun ölçülen değeridir.
- Tek istisna: alanı ihmal edilebilir (parça alanının yüz binde birinden ya da 30 tolerans karesinden küçük) ve
  kendi başına kurulamayan iğne yüzler, en çok **5 tolerans** uzaktaki komşu yüze katılır. Aksi halde o iğne yüzünden
  komşu büyük yüzlerin fasete dökülmesi gerekirdi. Kaç yüzün katıldığı ve oradaki sapma günlüğe yazılır,
  "en büyük sapma" değerine de yansır.
- Tolerans içinde bir yüzeye oturmayan bölge analitik yüze çevrilmez; düz faset olarak kalır. Detay silinmez.
- Kurulan her eğri yüz ayrı ayrı denetlenir: alanı kaynak üçgenlerle uyuşmalı, sınırı kendini kesmemeli, kenarları
  yüzeye oturmalı ve OpenCascade tarafından üçgenlenebilmeli. Geçemeyen yüz (yalnızca o yüz) fasete düşürülür.
- Yazılan STEP dosyası geri okunur ve geçerlilik denetiminden bir kez daha geçirilir (STEP toleransları saklamadığı
  için bellekte geçerli olan bir katı, CAD programında geçersiz açılabilir). Birleştirilmiş katı bu denetimden
  geçemezse gövdeler ayrı katılar olarak yazılır; o da geçemezse rapor "GÜVENİLİR DEĞİL" der.
- Her gövde bittiğinde alanı (kapalıysa hacmi de) üçgenlerle karşılaştırılır ve geçerlilik denetiminden geçirilir.
  Geçemezse gövde **yalnızca düzlem birleştirme** ile yeniden kurulur. O da geçemezse rapor "GÜVENİLİR DEĞİL" yazar;
  bu durumda çıktıyı kullanmayın.

## Açık ve bozuk mesh'ler

- Sıfır alanlı (üç köşesi bir doğru üzerinde) üçgenler dönüşümden önce onarılır; yüzey toleransın yarısından az oynar.
- Bir deliğin, yüzünün dış sınırına tek noktada değdiği yerlerde (sıfır et kalınlığı) o deliğin eğri yüzü düz
  fasetlerle kurulur; aksi halde oturtulan yay sınırı kıl payı keser ve CAD programları yüzü reddeder.
- İki üçgenden fazlasının birleştiği kenarlar (manifold olmayan mesh) sınır kabul edilir ve yüzey oradan ayrılır.
- Kapalı olmayan gövdeler katı değil, yüzey (kabuk) olarak yazılır; rapor "AÇIK YÜZEY" der.

## Sınırlar

- CAD'den çıkmış mekanik parçalar için tasarlandı. Tarama ve organik modellerde çoğu yüzey faset kalır.
- Vida dişi gibi helisel yüzeyler ve serbest biçimli (spline) yüzeyler tanınmaz; faset olarak kalır.
- 2-3 kenarlı çok kaba radyüsler silindir olarak tanınmayabilir.
- Karmaşık köşe birleşimlerinde bazı yüzler kurulamayıp fasete düşebilir; sonuç yine doğrudur ama yüz sayısı artar.
- Büyük dosyalarda (30 bin üçgen üzeri, bol eğri yüzeyli) dönüşüm dakikalar sürebilir. Süre sınırı dolan gövdede
  kalan bölgeler düz faset olarak bırakılır.
- İdealleştirme simetriyi aramaz; teğet yüzleri (radyüsleri) birlikte yeniden kurmaz, yalnızca yerinde bırakır.
  Bu yüzden bol radyüslü parçalarda idealleştirmenin kazancı küçüktür; asıl kazanç eksen hizalama, parçalar arası
  temas ve keskin kenarlı (prizmatik) parçalardaki küçük hatalardadır.
- Organik/heykel türü modellerde (yüzlerce parçalı figürler) dönüşüm çok uzun sürer ve sonuç faset ağırlıklı kalır.
