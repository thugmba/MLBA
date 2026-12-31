-- Numbers the headings inside each session so they match the session number:
--   Session 2.1  ->  2.1.1 Objective, 2.1.2 ..., 2.1.3 ...
-- Numbers stop at three levels; smaller headings stay unnumbered.
-- The same file is used in every course repository.
function Pandoc(doc)
  local session, item = nil, 0
  for _, b in ipairs(doc.blocks) do
    if b.t == "Header" then
      if b.level <= 2 then
        session = b.level == 2
          and pandoc.utils.stringify(b.content):match("^Session (%d+%.%d+)") or nil
        item = 0
      elseif session and b.level == 3 then
        item = item + 1
        b.content:insert(1, pandoc.Space())
        b.content:insert(1, pandoc.Span({ pandoc.Str(session .. "." .. item) },
          { class = "header-section-number" }))
      end
    end
  end
  return doc
end
