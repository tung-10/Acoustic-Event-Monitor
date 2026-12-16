# Raspberry Pi 4 I2S MEMS Microphone Setup

Hardware wiring and OS configuration for **Raspberry Pi 4 Model B Rev 1.2** (`Debian GNU/Linux 13 trixie`, kernel `6.18.50+rpt-rpi-v8`) wired to an **I2S MEMS (V829 / INMP441-style)** microphone.

## 1. Hardware Wiring (40-Pin GPIO Header)

| Mic Pin | Pi 4 Physical Pin | BCM / Function | Notes |
|---|---|---|---|
| **VDD (3.3V)** | Pin 1 | `3.3V` | Avoid 5V pins (Pin 2 & Pin 4) |
| **GND** | Pin 6 | `GND` | Ground |
| **SCK / BCLK** | Pin 12 | `GPIO18` (`PCM_CLK`) | I2S bit clock |
| **WS / LRCLK** | Pin 35 | `GPIO19` (`PCM_FS`) | I2S word select / frame sync |
| **SD / DOUT** | Pin 38 | `GPIO20` (`PCM_DIN`) | I2S serial data in |
| **L/R** | Pin 9 | `GND` | Selects **Left** channel (`Ch0`) |

## 2. Driver & OS Configuration

1. Boot Device Tree configuration in `/boot/firmware/config.txt` (under `[all]`):
   ```ini
   dtparam=i2s=on
   dtoverlay=googlevoicehat-soundcard
   ```
2. Active kernel modules:
   - `snd_soc_bcm2835_i2s`
   - `snd_soc_googlevoicehat_codec`
   - `snd_soc_rpi_simple_soundcard`
3. GPIO ALT0 (`a0`) pinmux (`pinctrl get 18,19,20`):
   - `GPIO18 = PCM_CLK`, `GPIO19 = PCM_FS`, `GPIO20 = PCM_DIN`
4. Verify ALSA capture device (`arecord -l`):
   - `card 3: sndrpigooglevoi [snd_rpi_googlevoicehat_soundcar], device 0`
