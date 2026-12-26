#include "environment_editor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EnvironmentEditor::EnvironmentEditor( ConstElementsFactory& lines, EnergyPointsFactory& points, EnvironmentZones& zones ) :
    m_lines( lines ),
    m_points( points ),
    m_zones( zones ),
    m_selectedLine( nullptr ),
    m_selectedPoint( nullptr ),
    m_selectedZone( nullptr ),
    m_selectedCorner( -1 ),
    m_dragMode( DragMode::NONE )
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
float EnvironmentEditor::Distance( const sf::Vector2f& a, const sf::Vector2f& b )
{
    const sf::Vector2f d = a - b;
    return std::sqrt(d.x * d.x + d.y * d.y);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
float EnvironmentEditor::DistanceToSegment( const sf::Vector2f& p, const sf::Vector2f& a, const sf::Vector2f& b )
{
    const sf::Vector2f ab = b - a;
    const float length2 = ab.x * ab.x + ab.y * ab.y;

    if (length2 <= 0.0F)
    {
        return Distance(p, a);
    }

    const sf::Vector2f ap = p - a;
    const float t = std::clamp((ap.x * ab.x + ap.y * ab.y) / length2, 0.0F, 1.0F);
    return Distance(p, a + ab * t);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
sf::Vector2f EnvironmentEditor::ToVector( const codeframe::Point2D<int>& p )
{
    return { (float)p.X(), (float)p.Y() };
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
codeframe::Point2D<int> EnvironmentEditor::ToPoint( const sf::Vector2f& v )
{
    return Point2D<int>( (int)std::lround(v.x), (int)std::lround(v.y) );
}

/*****************************************************************************/
/**
  * @brief Picks the nearest element: energy source, line end, then line body
 **
******************************************************************************/
void EnvironmentEditor::MouseDown( const sf::Vector2f& pos, const float pickRadius, const bool addCorner )
{
    Deselect();

    float bestDistance = std::numeric_limits<float>::max();

    // Energy sources, a little larger target than their drawn size
    for (unsigned int n = 0U; n < m_points.Count(); n++)
    {
        smart_ptr<EnergyPoint> point = smart_dynamic_pointer_cast<EnergyPoint>( m_points.Get( n ) );

        if (smart_ptr_isValid( point ))
        {
            const float d = Distance(pos, ToVector(point->Position.GetConstValue()));

            if ((d <= pickRadius * 1.5F) && (d < bestDistance))
            {
                bestDistance    = d;
                m_selectedPoint = point;
                m_dragMode      = DragMode::POINT;
            }
        }
    }

    // Lines, ends have priority over the body so a line can be reshaped
    for (unsigned int n = 0U; (n < m_lines.Count()) && (m_dragMode == DragMode::NONE); n++)
    {
        smart_ptr<ConstElementLine> line = smart_dynamic_pointer_cast<ConstElementLine>( m_lines.Get( n ) );

        if (smart_ptr_isValid( line ) == false)
        {
            continue;
        }

        const sf::Vector2f a = ToVector(line->StartPoint.GetConstValue());
        const sf::Vector2f b = ToVector(line->EndPoint.GetConstValue());

        const float dStart = Distance(pos, a);
        const float dEnd   = Distance(pos, b);
        const float dBody  = DistanceToSegment(pos, a, b);

        if ((dStart <= pickRadius) && (dStart < bestDistance))
        {
            bestDistance   = dStart;
            m_selectedLine = line;
            m_dragMode     = DragMode::LINE_START;
        }
        if ((dEnd <= pickRadius) && (dEnd < bestDistance))
        {
            bestDistance   = dEnd;
            m_selectedLine = line;
            m_dragMode     = DragMode::LINE_END;
        }
        if ((m_dragMode == DragMode::NONE) && (dBody <= pickRadius) && (dBody < bestDistance))
        {
            bestDistance   = dBody;
            m_selectedLine = line;
        }
    }

    // Zone corners before a line body (corners often sit on walls), zone edges only
    // when no line is near: a zone border may run along a wall
    if (m_dragMode == DragMode::NONE)
    {
        (void)PickZone( pos, pickRadius, addCorner, (smart_ptr_isValid( m_selectedLine ) == false) );
    }

    // A line picked by its body is checked against all lines first, then dragged as whole
    if (smart_ptr_isValid( m_selectedLine ) && (m_dragMode == DragMode::NONE))
    {
        m_dragMode = DragMode::LINE_WHOLE;
    }

    m_dragOrigin = pos;

    if (smart_ptr_isValid( m_selectedLine ))
    {
        m_startAtDrag = m_selectedLine->StartPoint.GetConstValue();
        m_endAtDrag   = m_selectedLine->EndPoint.GetConstValue();
        m_selectedLine->Selection().Select(); // shows it in the property editor
    }
    else if (smart_ptr_isValid( m_selectedPoint ))
    {
        m_startAtDrag = m_selectedPoint->Position.GetConstValue();
        m_selectedPoint->Selection().Select();
    }
    else if (smart_ptr_isValid( m_selectedZone ))
    {
        m_cornersAtDrag = m_selectedZone->GetCorners();
        m_selectedZone->Selection().Select();
    }
}

/*****************************************************************************/
/**
  * @brief Corners first, then edges. A Ctrl press on an edge inserts a corner
  *        at the nearest edge point and drags it
 **
******************************************************************************/
bool EnvironmentEditor::PickZone( const sf::Vector2f& pos, const float pickRadius, const bool addCorner, const bool edges )
{
    float bestDistance = std::numeric_limits<float>::max();

    for (unsigned int n = 0U; n < m_zones.Count(); n++)
    {
        smart_ptr<ZoneShape> zone = m_zones.GetShape( n );

        if (smart_ptr_isValid( zone ) == false)
        {
            continue;
        }

        const std::vector<sf::Vector2f>& corners = zone->GetCorners();

        for (size_t i = 0U; i < corners.size(); i++)
        {
            const float d = Distance( pos, corners[i] );

            if ((d <= pickRadius) && (d < bestDistance))
            {
                bestDistance     = d;
                m_selectedZone   = zone;
                m_selectedCorner = (int)i;
                m_dragMode       = DragMode::ZONE_CORNER;
            }
        }
    }

    if (smart_ptr_isValid( m_selectedZone ))
    {
        // A corner wins over a line body
        m_selectedLine = smart_ptr<ConstElementLine>( nullptr );
        return true;
    }

    if (edges == false)
    {
        return false;
    }

    size_t edgeIndex = 0U;

    for (unsigned int n = 0U; n < m_zones.Count(); n++)
    {
        smart_ptr<ZoneShape> zone = m_zones.GetShape( n );

        if (smart_ptr_isValid( zone ) == false)
        {
            continue;
        }

        const std::vector<sf::Vector2f>& corners = zone->GetCorners();

        for (size_t i = 0U; i < corners.size(); i++)
        {
            const float d = DistanceToSegment( pos, corners[i], corners[(i + 1U) % corners.size()] );

            if ((d <= pickRadius) && (d < bestDistance))
            {
                bestDistance     = d;
                m_selectedZone   = zone;
                m_selectedCorner = -1;
                m_dragMode       = DragMode::ZONE_WHOLE;
                edgeIndex        = i;
            }
        }
    }

    if (smart_ptr_isValid( m_selectedZone ) && addCorner)
    {
        std::vector<sf::Vector2f> corners = m_selectedZone->GetCorners();
        corners.insert( corners.begin() + (std::ptrdiff_t)(edgeIndex + 1U), pos );
        m_selectedZone->SetCorners( corners );
        m_selectedCorner = (int)(edgeIndex + 1U);
        m_dragMode       = DragMode::ZONE_CORNER;
    }

    return smart_ptr_isValid( m_selectedZone );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnvironmentEditor::MouseMove( const sf::Vector2f& pos )
{
    const sf::Vector2f shift = pos - m_dragOrigin;

    switch (m_dragMode)
    {
        case DragMode::POINT:
        {
            if (smart_ptr_isValid( m_selectedPoint ))
            {
                m_selectedPoint->Position.GetValue() = ToPoint(ToVector(m_startAtDrag) + shift);
            }
            break;
        }
        case DragMode::LINE_START:
        {
            m_selectedLine->StartPoint.GetValue() = ToPoint(ToVector(m_startAtDrag) + shift);
            break;
        }
        case DragMode::LINE_END:
        {
            m_selectedLine->EndPoint.GetValue() = ToPoint(ToVector(m_endAtDrag) + shift);
            break;
        }
        case DragMode::LINE_WHOLE:
        {
            m_selectedLine->StartPoint.GetValue() = ToPoint(ToVector(m_startAtDrag) + shift);
            m_selectedLine->EndPoint.GetValue()   = ToPoint(ToVector(m_endAtDrag) + shift);
            break;
        }
        case DragMode::ZONE_CORNER:
        {
            std::vector<sf::Vector2f> corners = m_cornersAtDrag;

            if (smart_ptr_isValid( m_selectedZone ) && (m_selectedCorner >= 0) && ((size_t)m_selectedCorner < corners.size()))
            {
                corners[(size_t)m_selectedCorner] += shift;
                m_selectedZone->SetCorners( corners );
            }
            break;
        }
        case DragMode::ZONE_WHOLE:
        {
            std::vector<sf::Vector2f> corners = m_cornersAtDrag;

            if (smart_ptr_isValid( m_selectedZone ))
            {
                for (sf::Vector2f& corner : corners)
                {
                    corner += shift;
                }
                m_selectedZone->SetCorners( corners );
            }
            break;
        }
        default:
        {
            break;
        }
    }
}

/*****************************************************************************/
/**
  * @brief Selection stays, only dragging ends
 **
******************************************************************************/
void EnvironmentEditor::MouseUp()
{
    m_dragMode = DragMode::NONE;
}

/*****************************************************************************/
/**
  * @brief A selected zone corner is removed (a zone keeps 3), otherwise the
  *        whole element
 **
******************************************************************************/
void EnvironmentEditor::DeleteSelected()
{
    if (smart_ptr_isValid( m_selectedLine ))
    {
        (void)m_lines.Dispose( m_selectedLine );
    }
    else if (smart_ptr_isValid( m_selectedPoint ))
    {
        (void)m_points.Dispose( m_selectedPoint );
    }
    else if (smart_ptr_isValid( m_selectedZone ))
    {
        std::vector<sf::Vector2f> corners = m_selectedZone->GetCorners();

        if ((m_selectedCorner >= 0) && ((size_t)m_selectedCorner < corners.size()) && (corners.size() > 3U))
        {
            corners.erase( corners.begin() + m_selectedCorner );
            m_selectedZone->SetCorners( corners );
        }
        else if (m_selectedCorner < 0)
        {
            (void)m_zones.Dispose( m_selectedZone );
        }
    }

    Deselect();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnvironmentEditor::Deselect()
{
    m_selectedLine   = smart_ptr<ConstElementLine>( nullptr );
    m_selectedPoint  = smart_ptr<EnergyPoint>( nullptr );
    m_selectedZone   = smart_ptr<ZoneShape>( nullptr );
    m_selectedCorner = -1;
    m_dragMode       = DragMode::NONE;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool EnvironmentEditor::HasSelection() const
{
    return smart_ptr_isValid( m_selectedLine ) || smart_ptr_isValid( m_selectedPoint ) || smart_ptr_isValid( m_selectedZone );
}

/*****************************************************************************/
/**
  * @brief Selected element may be removed elsewhere (eaten, property editor)
 **
******************************************************************************/
void EnvironmentEditor::Update()
{
    if (smart_ptr_isValid( m_selectedLine ))
    {
        bool found = false;
        for (unsigned int n = 0U; (n < m_lines.Count()) && (found == false); n++)
        {
            found = (smart_ptr_getRaw( m_lines.Get( n ) ) == static_cast<ObjectNode*>( smart_ptr_getRaw( m_selectedLine ) ));
        }
        if (found == false)
        {
            Deselect();
        }
    }
    else if (smart_ptr_isValid( m_selectedPoint ))
    {
        bool found = false;
        for (unsigned int n = 0U; (n < m_points.Count()) && (found == false); n++)
        {
            found = (smart_ptr_getRaw( m_points.Get( n ) ) == static_cast<ObjectNode*>( smart_ptr_getRaw( m_selectedPoint ) ));
        }
        if (found == false)
        {
            Deselect();
        }
    }
    else if (smart_ptr_isValid( m_selectedZone ))
    {
        bool found = false;
        for (unsigned int n = 0U; (n < m_zones.Count()) && (found == false); n++)
        {
            found = (smart_ptr_getRaw( m_zones.GetShape( n ) ) == smart_ptr_getRaw( m_selectedZone ));
        }
        if (found == false)
        {
            Deselect();
        }
    }
}

/*****************************************************************************/
/**
  * @brief Highlight of the selected element and its handles
 **
******************************************************************************/
void EnvironmentEditor::draw( sf::RenderTarget& target, sf::RenderStates states ) const
{
    if (smart_ptr_isValid( m_selectedPoint ))
    {
        sf::CircleShape ring(14.0F);
        ring.setOrigin({14.0F, 14.0F});
        ring.setPosition(ToVector(m_selectedPoint->Position.GetConstValue()));
        ring.setFillColor(sf::Color::Transparent);
        ring.setOutlineColor(sf::Color::Yellow);
        ring.setOutlineThickness(1.5F);
        target.draw(ring, states);
    }
    else if (smart_ptr_isValid( m_selectedLine ))
    {
        const sf::Vector2f a = ToVector(m_selectedLine->StartPoint.GetConstValue());
        const sf::Vector2f b = ToVector(m_selectedLine->EndPoint.GetConstValue());

        const sf::Vertex line[2] =
        {
            sf::Vertex{a, sf::Color::Yellow},
            sf::Vertex{b, sf::Color::Yellow}
        };
        target.draw(line, 2, sf::PrimitiveType::Lines, states);

        sf::RectangleShape handle({HANDLE_SIZE, HANDLE_SIZE});
        handle.setOrigin({HANDLE_SIZE * 0.5F, HANDLE_SIZE * 0.5F});
        handle.setFillColor(sf::Color::Yellow);

        handle.setPosition(a);
        target.draw(handle, states);
        handle.setPosition(b);
        target.draw(handle, states);
    }
    else if (smart_ptr_isValid( m_selectedZone ))
    {
        const std::vector<sf::Vector2f>& corners = m_selectedZone->GetCorners();
        sf::VertexArray                  border(sf::PrimitiveType::LineStrip);

        for (const sf::Vector2f& corner : corners)
        {
            border.append(sf::Vertex{corner, sf::Color::Yellow});
        }
        if (corners.empty() == false)
        {
            border.append(sf::Vertex{corners.front(), sf::Color::Yellow});
        }
        target.draw(border, states);

        // Every corner can be dragged, the selected one is larger
        for (size_t i = 0U; i < corners.size(); i++)
        {
            const float size = ((int)i == m_selectedCorner) ? HANDLE_SIZE * 1.8F : HANDLE_SIZE;

            sf::RectangleShape handle({size, size});
            handle.setOrigin({size * 0.5F, size * 0.5F});
            handle.setFillColor(sf::Color::Yellow);
            handle.setPosition(corners[i]);
            target.draw(handle, states);
        }
    }
}
