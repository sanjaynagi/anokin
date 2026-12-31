-- White space around tables and supplementary figure captions in the typst PDF.
-- A table title and its table are kept together on one page (neither is left alone at a page break).
local function title_text(b)
  if b.t ~= "Para" then return nil end
  local first = b.content[1]
  if first and first.t == "Strong" then return pandoc.utils.stringify(first) end
end
local function is_table_title(s) return s and (s:match("^Table %d") or s:match("^Supplementary Table %d")) end
local function is_supp_figure(s) return s and s:match("^Supplementary Figure %d") end

function Blocks(blocks)
  local out, i = {}, 1
  while i <= #blocks do
    local b, nxt = blocks[i], blocks[i + 1]
    local s = title_text(b)
    if is_table_title(s) and nxt and nxt.t == "Table" then
      local nrows = 0
      for _, tb in ipairs(nxt.bodies) do nrows = nrows + #tb.body end
      if nrows <= 12 then   -- short table: keep title and table together on one page
        local body = pandoc.write(pandoc.Pandoc({ b, nxt }), "typst")
        out[#out + 1] = pandoc.RawBlock("typst", "#v(1em)\n#block(breakable: false)[" .. body .. "]")
        i = i + 2
      else                  -- long table: it may break across pages, but the title stays with its first rows
        local body = pandoc.write(pandoc.Pandoc({ b }), "typst")
        out[#out + 1] = pandoc.RawBlock("typst", "#v(1em)\n#block(sticky: true)[" .. body .. "]")
        i = i + 1
      end
    elseif is_supp_figure(s) then
      out[#out + 1] = b
      out[#out + 1] = pandoc.RawBlock("typst", "#v(0.8em)")
      i = i + 1
    else
      out[#out + 1] = b
      i = i + 1
    end
  end
  return out
end
