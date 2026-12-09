# Sprite packs

JAXtari does not ship the Atari sprites itself. `install-sprites` downloads one of two
packs into `~/.local/share/jaxtari/sprites`:

- the **ROM pack**, with the original sprites, if you confirm that you own the original
  ROMs;
- the **alternative pack** otherwise. It is generated from the ROM pack by
  `scripts/create_custom_sprites.py` and replaces the original artwork, while games play
  exactly as with the ROM pack.

Each JAXtari release requires a sprite pack version (`REQUIRED_SPRITE_VERSION` in
`jaxtari/paths.py`). If the installed pack is older, JAXtari asks once whether to download
the new one, keeping your choice of ROM or alternative pack.

The alternative pack replaces sprites with simple blocks, so results obtained with it can
differ from results obtained with the ROM sprites. Game logic, rewards and episode
boundaries are the same.

## Version 2 (JAXtari 1.0)

Most of the changes are in the alternative pack. Sprites that used to be drawn in code
or shipped in the repository are now part of both packs.

### Alternative pack

- **Black backgrounds stay black (#402).** In v1, Breakout and other games had a gray
  instead of a black background: the generator filled each background row with its most
  common non-black color, so the playfield took on the color of the walls. v2 recolors
  backgrounds pixel by pixel. Layouts (walls, mazes, lanes) are unchanged and black stays
  black.
- **Grayscale observations keep the original contrast.** Every color change keeps the
  color's grayscale brightness (BT.601 luma, as used by the usual Atari grayscale
  preprocessing); only the hue changes. In Breakout, the 84×84 grayscale playfield is now
  identical to the one with ROM sprites.
- **Colors set in game code change too.** When the alternative pack is installed,
  JAXtari remaps the palette of every rendered frame in the same brightness-preserving
  way. This reaches colors the pack cannot change, such as the Pac-Man and Ms. Pac-Man
  mazes or the Centipede and Yars' Revenge colors.
- **Same gameplay as the ROM pack.** Some games read sprite files in their logic
  (collision maps, sprite shapes used as hitboxes, exactly matched colors). v1 broke
  these in 7 games: Air Raid did not start, and Alien, Bank Heist, Haunted House,
  Miniature Golf, Montezuma's Revenge and Venture played differently than with ROM
  sprites. v2 keeps exactly what game logic reads: with the same seed and actions, the
  game state is now identical to the ROM pack in all 70 games.
- **Less of the original artwork.**
  - Text, logos and score digits are solid blocks.
  - The 360 PNG previews of the original sprites are no longer included.
  - Sprites whose exact shape the game uses as a hitbox (e.g. in Montezuma's Revenge)
    keep their shape but get a new color.
  - Air Raid and Slot Machine art that used to be drawn in code is now in the packs, so
    it is replaced as well.
- **Known limitations.** A few small fonts are still drawn in code and look the same in
  both packs: the Skiing timer, the Up'n Down round number and the Slot Machine messages.

### Both packs

- **62 new sprites:**
  - Air Raid (32): player, explosions, building damage stages and score digits.
    Previously drawn from bitmaps in the game code.
  - Slot Machine (10): credit and wager digits. Previously drawn in code.
  - Klax (10): wave intro. Previously shipped in the repository.
  - Mod sprites previously shipped in the repository: Kaboom red bombs (2), Journey Escape
    smaller player (6), Seaquest tiny divers (2).
- **Removed:** `gravitar/enemy_orange_flipped.npy`, an unused screenshot.
- No other sprites changed for the original artwork; games render exactly as with v1.

### Code changes that come with v2

- Air Raid, Slot Machine and Klax load the sprites above from the pack. The copies in the
  repository and in the code were removed.
- Mods can derive a sprite from a pack sprite with the new `recolor` key in the asset
  config instead of shipping a recolored copy (used by Kaboom's green bomber).
- New artwork for mods still goes into `src/jaxtari/games/mods/<game>/sprites` as before.
- `scripts/create_custom_sprites.py` builds the alternative pack from the ROM pack and
  documents which files game logic depends on.

### Updating

Update JAXtari and confirm the download prompt, or run `install-sprites` to reinstall.

The installer unpacks the new pack over the existing folder. If you used the v1
alternative pack, its PNG previews stay on disk; nothing loads them. For a completely
clean install, delete `~/.local/share/jaxtari/sprites` (and any sprites of your own you
keep there) before reinstalling.
