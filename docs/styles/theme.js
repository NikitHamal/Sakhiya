/* Consica appearance: explicit Light or Dark, without a popup. */
(function () {
  var key = 'consica-theme';
  function read() {
    try {
      var value = localStorage.getItem(key);
      if (value === 'light' || value === 'dark') return value;
      value = localStorage.getItem('theme');
      if (value === 'light' || value === 'dark') return value;
    } catch (_) {}
    return 'light';
  }
  function apply(value) {
    document.documentElement.dataset.theme = value;
    document.documentElement.style.colorScheme = value;
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = value === 'dark' ? '#0b0c10' : '#ffffff';
    document.querySelectorAll('[data-theme-toggle]').forEach(function (button) {
      var label = value === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
      button.setAttribute('aria-label', label);
      button.title = label;
    });
  }
  function makeSelect(select) {
    if (select.dataset.customized) return;
    select.dataset.customized = 'true';
    select.tabIndex = -1;
    select.setAttribute('aria-hidden', 'true');
    var wrap = document.createElement('span');
    wrap.className = 'cs-select';
    wrap.setAttribute('data-custom-select', '');
    var trigger = document.createElement('button');
    trigger.type = 'button';
    trigger.className = 'cs-select-trigger';
    trigger.setAttribute('aria-haspopup', 'listbox');
    trigger.setAttribute('aria-expanded', 'false');
    trigger.setAttribute('aria-label', select.getAttribute('aria-label') || select.name || 'Choose an option');
    var mark = document.createElement('span');
    mark.className = 'cs-select-mark';
    mark.setAttribute('aria-hidden', 'true');
    var panel = document.createElement('span');
    panel.className = 'cs-select-options';
    panel.setAttribute('role', 'listbox');
    panel.setAttribute('tabindex', '-1');
    var id = 'cs-options-' + Math.random().toString(36).slice(2);
    panel.id = id;
    trigger.setAttribute('aria-controls', id);
    wrap.append(trigger, mark, panel);
    select.insertAdjacentElement('afterend', wrap);
    select.classList.add('cs-native-select');
    function close(restore) {
      wrap.classList.remove('open');
      trigger.setAttribute('aria-expanded', 'false');
      if (restore) trigger.focus();
    }
    function render() {
      trigger.textContent = select.selectedOptions.length ? select.selectedOptions[0].textContent : 'Choose…';
      trigger.appendChild(mark);
      trigger.disabled = select.disabled || select.options.length === 0;
      panel.replaceChildren();
      Array.from(select.options).forEach(function (option, index) {
        if (option.hidden) return;
        var item = document.createElement('button');
        item.type = 'button';
        item.className = 'cs-select-option';
        item.setAttribute('role', 'option');
        item.setAttribute('aria-selected', String(index === select.selectedIndex));
        item.tabIndex = index === select.selectedIndex ? 0 : -1;
        item.disabled = option.disabled;
        item.textContent = option.textContent;
        item.addEventListener('click', function () {
          if (option.disabled) return;
          select.selectedIndex = index;
          select.dispatchEvent(new Event('input', { bubbles: true }));
          select.dispatchEvent(new Event('change', { bubbles: true }));
          render();
          close(true);
        });
        item.addEventListener('keydown', function (event) {
          var items = Array.from(panel.querySelectorAll('[role="option"]:not(:disabled)'));
          var current = items.indexOf(item), next = null;
          if (event.key === 'ArrowDown') next = (current + 1) % items.length;
          if (event.key === 'ArrowUp') next = (current - 1 + items.length) % items.length;
          if (event.key === 'Home') next = 0;
          if (event.key === 'End') next = items.length - 1;
          if (next !== null && items.length) { event.preventDefault(); items[next].focus(); return; }
          if (event.key === 'Escape' || event.key === 'Tab') { close(event.key === 'Escape'); return; }
          if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); item.click(); }
        });
        panel.appendChild(item);
      });
    }
    function open() {
      if (trigger.disabled) return;
      document.querySelectorAll('.cs-select.open').forEach(function (other) {
        if (other === wrap) return;
        other.classList.remove('open');
        other.querySelector('.cs-select-trigger').setAttribute('aria-expanded', 'false');
      });
      wrap.classList.add('open');
      trigger.setAttribute('aria-expanded', 'true');
      render();
      var choices = panel.querySelectorAll('[role="option"]:not(:disabled)');
      (choices[select.selectedIndex] || choices[0])?.focus();
    }
    trigger.addEventListener('click', function () { if (wrap.classList.contains('open')) close(false); else open(); });
    trigger.addEventListener('keydown', function (event) {
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp' || event.key === 'Enter' || event.key === ' ') { event.preventDefault(); open(); }
    });
    select.addEventListener('change', render);
    select.addEventListener('input', render);
    var optionsObserver = new MutationObserver(render);
    optionsObserver.observe(select, { childList: true, subtree: true, attributes: true, attributeFilter: ['disabled', 'label', 'selected', 'value'] });
    render();
  }
  function setup() {
    document.querySelectorAll('select').forEach(makeSelect);
    document.addEventListener('click', function (event) {
      if (!event.target.closest('.cs-select')) document.querySelectorAll('.cs-select.open').forEach(function (wrap) {
        wrap.classList.remove('open');
        wrap.querySelector('.cs-select-trigger').setAttribute('aria-expanded', 'false');
      });
    });
    new MutationObserver(function (records) {
      records.forEach(function (record) { record.addedNodes.forEach(function (node) {
        if (node.nodeType !== 1) return;
        if (node.matches('select')) makeSelect(node);
        node.querySelectorAll?.('select').forEach(makeSelect);
      }); });
    }).observe(document.body, { childList: true, subtree: true });
  }
  apply(read());
  document.addEventListener('click', function (event) {
    if (!event.target.closest('[data-theme-toggle]')) return;
    var value = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem(key, value); } catch (_) {}
    apply(value);
  });
  window.addEventListener('storage', function (event) { if (event.key === key || event.key === null) apply(read()); });
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', setup, { once: true }); else setup();
})();
