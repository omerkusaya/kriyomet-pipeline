# Kriyomet veri pipeline'ları

Bu klasör, Kriyomet web uygulamasının kullandığı hava tahmini ve yardımcı coğrafi verileri indirir, işler ve Cloudflare R2'ye yayımlar. Pipeline'lar birbirinden bağımsız çalıştırılabilir. Zamanlanmış çalıştırmalar Cloudflare Scheduler tarafından tetiklenir; GitHub Actions iş akışları da elle başlatma ve izleme için kullanılabilir.

## Veri akışı

1. Kaynak modelin en güncel tamamlanmış tahmin çalıştırması bulunur.
2. GRIB, NetCDF veya GeoTIFF verileri indirilip gerekli alan ve zaman adımlarına göre çözülür.
3. Harita katmanları, istasyon tahminleri, ensemble karoları veya yardımcı veri ürünleri hazırlanır.
4. Ürünler R2'ye yüklenir; güncel manifest dosyaları web uygulamasının kullanacağı yolları ve veri kapsamını bildirir.

Her iş hattı kendi kaynağını ve çıktı setini yönetir. Ortak işlemler `core/` altında bulunsa da modeller tek bir toplu çalıştırmaya bağlı değildir.

## Klasör yapısı

```text
kriyomet-pipeline/
├── core/
│   ├── ensemble_grid.py  # Ensemble verisini coğrafi karolara dönüştürme ve yayımlama
│   ├── r2.py             # Cloudflare R2'ye JSON ve dosya yükleme
│   ├── render.py         # Tahmin alanlarından harita katmanları üretme
│   └── stations.py       # İstasyon kataloğu, grid örnekleme ve istasyon çıktıları
├── fetchers/
│   ├── arpege.py         # Météo-France ARPEGE
│   ├── cams.py           # CAMS hava kalitesi ve UV verileri
│   ├── dem_builder.py    # Copernicus DEM karo üretimi
│   ├── ecmwf.py          # ECMWF IFS deterministik
│   ├── ensemble_ecmwf.py # ECMWF ENS
│   ├── ensemble_gefs.py  # NOAA GEFS
│   ├── ensemble_geps.py  # ECCC GEPS
│   ├── gem.py            # ECCC GEM
│   ├── gfs.py            # NOAA GFS
│   └── icon_eu.py        # DWD ICON-EU
├── .github/workflows/    # Elle çalıştırılabilen GitHub Actions iş akışları
├── requirements.txt      # Python bağımlılıkları
└── test_r2.py            # R2 kimlik bilgileri ve yükleme için bağlantı kontrolü
```

## Üretilen veriler

Ürünler, R2 bucket'ında `v1/` altında yayımlanır. Başlıca yollar:

| Yol | İçerik |
| --- | --- |
| `v1/manifests/{model}.json` | Deterministik modelin güncel çalıştırması, harita katmanları ve istasyon veri yolları |
| `v1/maps/{model}/{runId}/...` | Türkiye ve Avrupa alanları için harita katmanları |
| `v1/stations/catalog.json` | İstasyon kataloğu |
| `v1/stations/{model}/{group}.json` | Güncel çalıştırmanın gruplanmış istasyon verileri |
| `v1/stations_runs/{model}/{runId}/{group}.json` | İstasyon çalıştırma arşivi |
| `v1/manifests/ens_{model}.json`, `v1/ensemble/...` | Ensemble manifestleri ve coğrafi veri karoları |
| `v1/manifests/cams.json`, `v1/airquality/...` | Hava kalitesi ve ilgili CAMS ürünleri |
| `v1/manifests/dem.json`, `v1/dem/...` | Yükseklik modeli karoları ve manifesti |

Model kimlikleri: `icon_eu`, `ecmwf_01`, `arpege`, `gfs_025` ve `gem_015`. Ensemble çıktıları ECMWF ENS, GEFS ve GEPS için ayrı yayımlanır.

## Gereksinimler

- Python 3.11 veya 3.12. GitHub Actions iş akışları bu sürümleri kullanır.
- `requirements.txt` içindeki Python paketleri.
- GRIB okuyan iş hatları için sistem seviyesinde ecCodes kütüphanesi. GitHub Actions bunu Ubuntu üzerinde kurar; bazı kaynaklar için `libaec` ve `libopenjp2` gibi ek kod çözücüler de kurulur.
- Yükleme yapan iş hatları için Cloudflare R2 erişim bilgileri.
- CAMS iş hattı için Copernicus Atmosphere Data Store API anahtarı.

Yerel çalıştırma, özellikle ecCodes ve GRIB kod çözücüleri nedeniyle Linux veya bu sistem kütüphanelerini sağlayan uyumlu bir ortamda daha kolaydır. GitHub Actions workflow dosyaları, gerekli sistem paketlerinin örnek kurulumunu içerir.

## Yapılandırma

R2'ye yazan iş hatları aşağıdaki ortam değişkenlerini bekler:

| Değişken | Açıklama |
| --- | --- |
| `R2_ACCOUNT_ID` | Cloudflare hesap kimliği; S3 uyumlu R2 uç noktası için kullanılır |
| `R2_ACCESS_KEY_ID` | R2 erişim anahtarı |
| `R2_SECRET_ACCESS_KEY` | R2 gizli anahtarı |
| `R2_BUCKET` | Çıktıların yükleneceği bucket adı |

Ek değişkenler:

| Değişken | Kullanım |
| --- | --- |
| `CAMS_ADS_KEY` | `fetchers.cams` tarafından kullanılan Copernicus ADS API anahtarı |
| `R2_PUBLIC_URL` | İstasyon geçmişi ve ECMWF manifesti okunurken kullanılan herkese açık R2 adresi; kodda varsayılan adres tanımlıdır |
| `FORCE_RUN` | ECMWF iş hattında `1`, `true` veya `yes` değeri verilirse mevcut çalıştırma kontrolünü zorlar |

GitHub Actions ortamında R2 bilgileri repository secrets üzerinden aktarılır. `CAMS_ADS_KEY` de CAMS workflow'unda secret olarak tanımlanmalıdır. Yerel kullanımda bu değişkenleri çalıştırma ortamında tanımlayın; gizli anahtarları kaynak dosyalara veya depoya eklemeyin.

## Kurulum ve yerel çalıştırma

Linux ortamında, `kriyomet-pipeline` klasöründeyken:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

GRIB kullanan pipeline'ı çalıştırmadan önce sistem ecCodes paketini ve ilgili codec paketlerini kurun. Örnek Ubuntu paketleri için ilgili dosyadaki `.github/workflows/*.yml` adımlarına bakın.

Gerekli ortam değişkenlerini ayarladıktan sonra tek bir pipeline şu şekilde çalıştırılır:

```bash
python -m fetchers.icon_eu
```

Modül adını aşağıdaki tabloya göre değiştirin. Her komut yalnızca o iş hattını başlatır.

| İş hattı | Komut | Not |
| --- | --- | --- |
| ICON-EU | `python -m fetchers.icon_eu` | Deterministik tahmin ve istasyon/harita çıktıları |
| ECMWF IFS | `python -m fetchers.ecmwf` | Deterministik tahmin ve istasyon/harita çıktıları |
| ARPEGE | `python -m fetchers.arpege` | Deterministik tahmin ve istasyon/harita çıktıları |
| NOAA GFS | `python -m fetchers.gfs` | Deterministik tahmin ve istasyon/harita çıktıları |
| ECCC GEM | `python -m fetchers.gem` | Deterministik tahmin ve istasyon/harita çıktıları |
| ECMWF ENS | `python -m fetchers.ensemble_ecmwf` | Ensemble karoları |
| NOAA GEFS | `python -m fetchers.ensemble_gefs` | Ensemble karoları |
| ECCC GEPS | `python -m fetchers.ensemble_geps` | Ensemble karoları |
| CAMS | `python -m fetchers.cams` | `CAMS_ADS_KEY` gerektirir |
| DEM oluşturucu | `python -m fetchers.dem_builder` | Copernicus yükseklik karolarını üretip R2'ye yükler |

R2 bağlantısını sınamak için `R2_*` değişkenlerini ayarlayıp şu komutu çalıştırabilirsiniz:

```bash
python test_r2.py
```

Bu kontrol bucket'a `v1/health.json` yazar; salt okunur bir test değildir.

## Zamanlama ve GitHub Actions

`.github/workflows/` altındaki iş akışları `workflow_dispatch` ile elle başlatılabilir. Üretim ortamındaki zamanlanmış çalıştırma Cloudflare Scheduler tarafından tetiklenir. Scheduler ayarları bu depoda tutulmadığından çalıştırma saatleri ve tetikleme bağlantıları Cloudflare tarafında yönetilir.

Model iş akışları, aynı modelin eşzamanlı çalıştırmalarını engellemek için concurrency grupları tanımlar. Ensemble, CAMS ve DEM iş akışları da ayrı iş akışları olarak çalıştırılır. DEM oluşturucu normal tahmin güncellemesinden ziyade ilk kurulum veya yeniden üretim içindir.

## Lisans ve veri kaynakları

Pipeline, ECMWF, NOAA, DWD, Météo-France, ECCC, Copernicus/CAMS, Copernicus DEM ve GeoNames gibi dış veri kaynaklarından yararlanır. Kaynağa göre atıf ve kullanım şartları değişebilir; uygulamadaki lisans/atıf metinlerini ve sağlayıcı koşullarını koruyun. ECMWF ve diğer kaynaklar için iş hattı çıktılarında veya uygulamada belirtilen atıfları kaldırmayın.
