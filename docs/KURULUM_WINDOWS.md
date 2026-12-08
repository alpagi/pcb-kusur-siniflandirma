# Windows kurulum rehberi (diğer PC)

Bu PC'de yapılacaklar: **canlı demo**, **kesin hız ölçümü** (demo bu cihazda olduğu için) ve
ağır işler (INT8 nicemleme, sağlamlık testi). Eğitim yine Kaggle'da.

Komutlar **PowerShell** içindir. Her komutu ayrı ayrı yapıştırıp Enter'a bas.
Bir adım hata verirse çıktının son 20 satırını kopyalayıp getir.

---

## 0. Bir kez: Python, Git ve GitHub CLI

```powershell
winget install -e --id Python.Python.3.12
winget install -e --id Git.Git
winget install -e --id GitHub.cli
```

Kurulumdan sonra **PowerShell'i kapatıp yeniden aç** (yeni komutlar ancak o zaman tanınır). Kontrol:

```powershell
py -3.12 --version
git --version
gh --version
```

GitHub'a giriş (repo gizli olduğu için gerekli; tarayıcı açılır, ekrandaki kodu gir):

```powershell
gh auth login
```

> Repo `alpagi` hesabında gizli. Başka bir GitHub hesabıyla giriliyorsa o hesabın reponun
> Settings → Collaborators bölümünden eklenmiş olması gerekir.

## 1. Projeyi indir

Projeyi koymak istediğin klasöre geç (örnek: Masaüstü), sonra:

```powershell
cd $HOME\Desktop
gh repo clone alpagi/pcb-kusur-siniflandirma
cd pcb-kusur-siniflandirma
git switch ek-ozellikler
```

> `ek-ozellikler` dalı yeni demoyu içerir. `main`'e birleştirilince bu satıra gerek kalmaz.

## 2. Python ortamı

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```

Grad-CAM de çalıştırılacaksa (PyTorch, ~1 GB) ayrıca:

```powershell
.venv\Scripts\python -m pip install -r requirements-torch.txt
```

> Bütün komutlarda `.venv\Scripts\python` kullanılır; ortamı "activate" etmek gerekmez
> (Windows'un betik izni engeline takılmamak için böyle).

Türkçe/özel karakterli çıktılar için (bir kez, bu PowerShell oturumunda):

```powershell
$env:PYTHONUTF8 = "1"
```

## 3. Veri: DeepPCB ve `veri/`

```powershell
git clone https://github.com/tangsanli5201/DeepPCB.git
.venv\Scripts\python prepare_deeppcb.py --src DeepPCB/PCBData --out veri
```

Çıktı **tam olarak** şu olmalı (farklıysa dur ve haber ver):

```
val  :  150 goruntu ->  1059 kusur  {'copper': 146, 'mousebite': 212, 'open': 198, 'pinhole': 164, 'short': 167, 'spur': 172}
train:  850 goruntu ->  5814 kusur  {'copper': 864, 'mousebite': 1167, 'open': 1085, 'pinhole': 867, 'short': 861, 'spur': 970}
test :  500 goruntu ->  3140 kusur  {'copper': 464, 'mousebite': 586, 'open': 659, 'pinhole': 470, 'short': 478, 'spur': 483}
```

## 4. Eğitilmiş modeller (GitHub Release)

```powershell
gh release download v1-temel -p cikti_v1_seed42.zip
gh release download v2-bilimsel -p cikti_seeds_43_44.zip
Expand-Archive cikti_v1_seed42.zip -DestinationPath . -Force
Expand-Archive cikti_seeds_43_44.zip -DestinationPath . -Force
```

Sonuçta `cikti\` (seed 42, `.pt` + `.onnx`), `cikti_s43\` ve `cikti_s44\` (yalnızca `.onnx`) klasörleri
olmalı. Kontrol:

```powershell
(Get-ChildItem cikti\*.onnx).Count
(Get-ChildItem cikti_s43\*.onnx).Count
```

İkisi de `6` yazmalı.

## 5. Doğrulama: testler

```powershell
.venv\Scripts\python -m pytest -q
```

Beklenen: hepsi geçer (`31 passed`; PyTorch kurulmadıysa 1 test atlanır: `30 passed, 1 skipped`).

## 6. Canlı demo

```powershell
.venv\Scripts\python demo.py --source veri/test
```

Tek pencere açılır (1280×720): solda modelin gördüğü kesim, ortada kusurun geldiği kart, sağda
tahmin ve 6 modelin karşılaştırması. Tuşların çalışması için önce pencereye bir kez tıkla.

| Tuş | Ne yapar |
|---|---|
| `1`–`6` | Model değiştir |
| `n` / boşluk, `p` | Sonraki / önceki görüntü |
| `b` | 6 modelin hızını aynı kesimde ölç |
| `t` | Kartı kusursuz şablonla yan yana göster (tekrar basınca geri döner) |
| `a` | Aynı kartta 6 modelin tahminleri (tekrar basınca geri döner) |
| `q` | Çıkış |

Kontrol listesi (Windows denemesi için): pencere açılıyor mu, tuşlar çalışıyor mu, `t` ve `a`
aynı pencerede açılıp kapanıyor mu, yazılar okunuyor mu, ekran projektöre sığıyor mu.

## 7. Kesin hız ölçümü (rapordaki hız tablosu)

Hazırlık:
1. **Şarj aletini tak.**
2. Windows güç modunu **En iyi performans** yap (Ayarlar → Sistem → Güç ve pil → Güç modu).
3. Tarayıcı, demo ve diğer uygulamaları **kapat**.

Ölçümü üç kez çalıştır (her biri birkaç dakika):

```powershell
.venv\Scripts\python benchmark.py --dir cikti
Copy-Item cikti\benchmark.json cikti\benchmark_1.json
.venv\Scripts\python benchmark.py --dir cikti
Copy-Item cikti\benchmark.json cikti\benchmark_2.json
.venv\Scripts\python benchmark.py --dir cikti
Copy-Item cikti\benchmark.json cikti\benchmark_3.json
```

Her koşunun ekrana yazdığı tabloyu kopyalayıp getir (ya da `cikti\benchmark_1..3.json`
dosyalarını commit et). Raporda cihaz adı, iş parçacığı sayısı (4) ve üç koşunun medyanı yazılacak.

## 8. Sonuçları geri göndermek (git)

```powershell
git add cikti/benchmark*.json cikti/tablo.csv
git commit -m "Windows PC kesin hiz olcumu"
git push
```

> `veri/`, `DeepPCB/`, `.venv/`, zip'ler ve model dosyaları `.gitignore` sayesinde repoya girmez.

## Sık karşılaşılan sorunlar

| Belirti | Çözüm |
|---|---|
| `py` ya da `git` tanınmıyor | PowerShell'i kapatıp yeniden aç; olmazsa bilgisayarı yeniden başlat |
| `gh repo clone` izin hatası | `gh auth login` yapılmadı ya da hesap collaborator değil |
| `prepare_deeppcb.py` sayıları farklı | DeepPCB klonu eksik olabilir; `DeepPCB\PCBData\test.txt` var mı bak |
| Demo penceresi açılmıyor | `pip install -r requirements.txt` tamamlandı mı; `opencv-python` kurulu mu |
| Demo ortadaki kartı göstermiyor | `DeepPCB\PCBData` yok ya da farklı yerde: `--pcb <yol>` ver |
| Yazılarda bozuk karakter | `$env:PYTHONUTF8 = "1"` sonra komutu yeniden çalıştır |
