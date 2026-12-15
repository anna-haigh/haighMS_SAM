-- Write math with $...$ / $$...$$ instead of pandoc's default \(...\) / \[...\].
-- The rendered PDF is unchanged; this only affects the kept .tex source, so it
-- can be pasted into editors (e.g. the Google Docs LaTeX plugins) that only
-- recognize the dollar delimiters.

if FORMAT:match('latex') then
  function Math(el)
    if el.mathtype == 'InlineMath' then
      return pandoc.RawInline('latex', '$' .. el.text .. '$')
    else
      return pandoc.RawInline('latex', '$$' .. el.text .. '$$')
    end
  end
end
