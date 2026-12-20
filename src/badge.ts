const site = 'https://advent-of-slop.quesma.com';

const css = `
  nav {
    position: fixed;
    top: 0;
    right: 0;
    z-index: 2147483647;
    display: flex;
    max-width: 100vw;
    white-space: nowrap;
    background: #0f3b2d;
    font: 700 0.8125rem/1.2 system-ui, sans-serif;
  }
  a,
  button {
    flex: none;
  }
  a {
    padding: 0.35rem 0.6rem;
    color: #f6ecd6;
    text-decoration: none;
  }
  a:hover {
    text-decoration: underline;
  }
  .site {
    font-weight: 400;
  }
  .day {
    background: #b8232f;
  }
  /* Always one row: where the window is too narrow for it, the name is cut short. */
  .name {
    flex: 0 1 auto;
    min-width: 0;
    overflow: hidden;
    color: #e2ab2f;
    text-overflow: ellipsis;
  }
  button {
    border: 0;
    padding: 0.35rem 0.6rem;
    background: none;
    color: #e2ab2f;
    font: inherit;
    text-align: left;
    cursor: pointer;
  }
  button:hover {
    text-decoration: underline;
  }
  .share {
    background: #e2ab2f;
    color: #1c1a17;
  }
  .menu {
    position: absolute;
    top: 100%;
    right: 0;
    display: flex;
    flex-direction: column;
    background: #0f3b2d;
  }
  .menu[hidden] {
    display: none;
  }
  .menu a,
  .menu button {
    display: flex;
    align-items: center;
    gap: 0.5em;
    padding: 0.4rem 0.75rem;
  }
  svg {
    width: 1em;
    height: 1em;
    fill: currentColor;
  }
`;

// Where the page can be shared. `icon` is the path of the network's mark, in a 24 by 24 box.
type Network = { name: string; icon: string; href: (address: string, title: string) => string };

const query = (base: string, values: Record<string, string>): string => `${base}?${new URLSearchParams(values)}`;

const networks: Network[] = [
  {
    name: 'X',
    icon: 'M18.901 1.153h3.68l-8.04 9.19L24 22.846h-7.406l-5.8-7.584-6.638 7.584H.474l8.6-9.83L0 1.154h7.594l5.243 6.932ZM17.61 20.644h2.039L6.486 3.24H4.298Z',
    href: (url, text) => query('https://x.com/intent/post', { text, url }),
  },
  {
    name: 'LinkedIn',
    icon: 'M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433c-1.144 0-2.063-.926-2.063-2.065 0-1.138.92-2.063 2.063-2.063 1.14 0 2.064.925 2.064 2.063 0 1.139-.925 2.065-2.064 2.065zm1.782 13.019H3.555V9h3.564v11.452z',
    href: (url) => query('https://www.linkedin.com/sharing/share-offsite/', { url }),
  },
  {
    name: 'Bluesky',
    icon: 'M12 10.8c-1.087-2.114-4.046-6.053-6.798-7.995C2.566.944 1.561 1.266.902 1.565.139 1.908 0 3.08 0 3.768c0 .69.378 5.65.624 6.479.815 2.736 3.713 3.66 6.383 3.364.136-.02.275-.039.415-.056-.138.022-.276.04-.415.056-3.912.58-7.387 2.005-2.83 7.078 5.013 5.19 6.87-1.113 7.823-4.308.953 3.195 2.05 9.271 7.733 4.308 4.267-4.308 1.172-6.498-2.74-7.078a8.741 8.741 0 0 1-.415-.056c.14.017.279.036.415.056 2.67.297 5.568-.628 6.383-3.364.246-.828.624-5.79.624-6.478 0-.69-.139-1.861-.902-2.206-.659-.298-1.664-.62-4.3 1.24C16.046 4.748 13.087 8.687 12 10.8Z',
    href: (url, text) => query('https://bsky.app/intent/compose', { text: `${text} ${url}` }),
  },
  {
    name: 'Facebook',
    icon: 'M13.874 22.6V12.142h2.796l.532-3.47h-3.328v-2.25c0-.949.465-1.874 1.956-1.874h1.514V1.596s-1.374-.235-2.686-.235c-2.741 0-4.533 1.662-4.533 4.669v2.643H7.078v3.47h3.047V22.6z',
    href: (u) => query('https://www.facebook.com/sharer/sharer.php', { u }),
  },
];

const mark = (icon: string): SVGSVGElement => {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  path.setAttribute('d', icon);
  svg.append(path);
  return svg;
};

const button = (text: string): HTMLButtonElement => {
  const made = document.createElement('button');
  made.type = 'button';
  made.textContent = text;
  return made;
};

// "Share", at the right end of the label: a click opens a list of the networks and "Copy link" under it. What is
// shared is this page, under its own title.
const share = (host: HTMLElement): [HTMLButtonElement, HTMLElement] => {
  const opener = button('Share');
  opener.className = 'share';
  opener.setAttribute('aria-expanded', 'false');
  const menu = document.createElement('div');
  menu.className = 'menu';
  menu.hidden = true;

  const links = networks.map(({ name, icon, href }) => {
    const anchor = document.createElement('a');
    anchor.target = '_blank';
    anchor.rel = 'noopener';
    anchor.append(mark(icon), name);
    return { anchor, href };
  });
  const copy = button('Copy link');
  menu.append(...links.map(({ anchor }) => anchor), copy);

  const address = (): string => location.origin + location.pathname;
  let shown = false;
  const open = (next: boolean): void => {
    shown = next;
    menu.hidden = !shown;
    opener.setAttribute('aria-expanded', String(shown));
    copy.textContent = 'Copy link';
    // The page may have set its title since it loaded.
    if (shown) for (const { anchor, href } of links) anchor.href = href(address(), document.title);
  };

  opener.addEventListener('click', () => open(!shown));
  copy.addEventListener('click', async () => {
    await navigator.clipboard.writeText(address());
    copy.textContent = 'Link copied';
  });
  document.addEventListener('click', (event) => {
    if (!event.composedPath().includes(host)) open(false);
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') open(false);
  });
  return [opener, menu];
};

const link = (part: 'site' | 'day' | 'name', href: string, text: string): HTMLAnchorElement => {
  const anchor = document.createElement('a');
  anchor.className = part;
  anchor.href = href;
  anchor.textContent = text;
  return anchor;
};

class AdventBadge extends HTMLElement {
  connectedCallback(): void {
    const day = Number(this.getAttribute('day'));
    if (!Number.isInteger(day) || day < 1 || day > 24) {
      throw new Error(`<advent-badge> needs day="1" to day="24", got ${this.getAttribute('day')}`);
    }
    const name = this.getAttribute('name');
    if (name === null || name.trim() === '') {
      throw new Error('<advent-badge> needs name="...", the title of its day, such as name="Living fishtank"');
    }
    const style = document.createElement('style');
    style.textContent = css;
    const label = document.createElement('nav');
    const door = link('day', `${site}/day/${day}/`, String(day));
    door.setAttribute('aria-label', `Day ${day}`);
    label.append(
      link('site', `${site}/`, 'Advent of AI Slop'),
      door,
      link('name', `${site}/day/${day}/`, name),
      ...share(this),
    );
    this.attachShadow({ mode: 'open' }).append(style, label);
  }
}

customElements.define('advent-badge', AdventBadge);
