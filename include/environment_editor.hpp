#ifndef ENVIRONMENT_EDITOR_HPP_INCLUDED
#define ENVIRONMENT_EDITOR_HPP_INCLUDED

#include <SFML/Graphics.hpp>
#include <smartpointer.h>

#include "drawable_object.hpp"
#include "const_elements_factory.hpp"
#include "const_element_line.hpp"
#include "energy_points_factory.hpp"
#include "energy_point.hpp"
#include "environment_zones.hpp"
#include "zone_shape.hpp"

/*****************************************************************************/
/**
  * @brief Mouse editing of the world: select, move and delete wall lines,
  *        energy sources and zone shapes (corners, Ctrl+click on an edge adds
  *        a corner). Selected element is shown in the property editor.
 **
******************************************************************************/
class EnvironmentEditor : public DrawableObject
{
    public:
                 EnvironmentEditor( ConstElementsFactory& lines, EnergyPointsFactory& points, EnvironmentZones& zones );
        virtual ~EnvironmentEditor() = default;

        // addCorner: a press on a zone edge inserts a corner there
        void MouseDown( const sf::Vector2f& pos, const float pickRadius, const bool addCorner );
        void MouseMove( const sf::Vector2f& pos );
        void MouseUp();

        void DeleteSelected();
        void Deselect();
        bool HasSelection() const;

        // Drops the selection when the element was removed elsewhere (eaten, property editor)
        void Update();

        void draw( sf::RenderTarget& target, sf::RenderStates states ) const override;

    private:
        enum class DragMode { NONE, POINT, LINE_START, LINE_END, LINE_WHOLE, ZONE_CORNER, ZONE_WHOLE };

        static constexpr float HANDLE_SIZE = 6.0F; // pixels

        static float DistanceToSegment( const sf::Vector2f& p, const sf::Vector2f& a, const sf::Vector2f& b );
        static float Distance( const sf::Vector2f& a, const sf::Vector2f& b );
        static sf::Vector2f ToVector( const codeframe::Point2D<int>& p );
        static codeframe::Point2D<int> ToPoint( const sf::Vector2f& v );

        // Zone corner under the cursor, or an edge when edges is true. False when none
        bool PickZone( const sf::Vector2f& pos, const float pickRadius, const bool addCorner, const bool edges );

        ConstElementsFactory&       m_lines;
        EnergyPointsFactory&        m_points;
        EnvironmentZones&           m_zones;

        smart_ptr<ConstElementLine> m_selectedLine;
        smart_ptr<EnergyPoint>      m_selectedPoint;
        smart_ptr<ZoneShape>        m_selectedZone;
        int                         m_selectedCorner;   ///< -1 = whole zone

        DragMode                    m_dragMode;
        sf::Vector2f                m_dragOrigin;
        codeframe::Point2D<int>     m_startAtDrag;
        codeframe::Point2D<int>     m_endAtDrag;
        std::vector<sf::Vector2f>   m_cornersAtDrag;
};

#endif // ENVIRONMENT_EDITOR_HPP_INCLUDED
