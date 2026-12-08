// Lazy video playback: a gallery video loads and plays only while it is on screen.
document.addEventListener('DOMContentLoaded', () => {
  const videos = document.querySelectorAll('video[data-lazy]');
  if (!('IntersectionObserver' in window)) {
    videos.forEach((v) => { v.src = v.dataset.src; v.play().catch(() => {}); });
    return;
  }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      const v = e.target;
      if (e.isIntersecting) {
        if (!v.src) { v.src = v.dataset.src; }
        v.play().catch(() => {});
      } else if (!v.paused) {
        v.pause();
      }
    });
  }, { rootMargin: '200px 0px', threshold: 0.05 });
  videos.forEach((v) => io.observe(v));

  const copy = document.getElementById('copy-bibtex');
  if (copy) {
    copy.addEventListener('click', () => {
      const text = document.getElementById('bibtex').innerText;
      navigator.clipboard.writeText(text).then(() => { copy.innerText = 'Copied'; setTimeout(() => { copy.innerText = 'Copy'; }, 1500); })
        .catch(() => { const r = document.createRange(); r.selectNode(document.getElementById('bibtex')); window.getSelection().addRange(r); });
    });
  }
});
